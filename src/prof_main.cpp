#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace ds41;

static double time_cb(Engine& eng, int iters, auto&& encode_fn) {
    // Warmup
    mm_cmd_begin(eng.ctx); mm_enc_begin(eng.ctx);
    encode_fn();
    mm_enc_end(eng.ctx); mm_cmd_submit_and_wait(eng.ctx, nullptr);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        mm_cmd_begin(eng.ctx); mm_enc_begin(eng.ctx);
        encode_fn();
        mm_enc_end(eng.ctx); mm_cmd_submit_and_wait(eng.ctx, nullptr);
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
}

int main(int argc, char** argv) {
    const char* env_model = std::getenv("MODEL_DIR");
    if (!env_model || !env_model[0]) env_model = std::getenv("DS41_MODEL_DIR");
    std::string default_model = env_model ? std::string(env_model)
        : (std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless");
    std::string model_dir = (argc > 1) ? argv[1] : default_model;
    std::string metallib  = (argc > 2) ? argv[2] : "build/ds41.metallib";

    Engine eng;
    if (!eng.init(model_dir, metallib)) return 1;

    // Seed valid routing & positions on slot 0 at pos=256
    eng.reset_slot(0);
    auto& sl = eng.slots[0];
    sl.pos = 256;
    for (int k = 0; k < KV_SRC_COUNT; ++k) sl.comp_len[k] = 256 / COMPRESS_RATIOS[KV_SRC_LAYERS[k]];

    for (int M : {1, 6, 20, 32, 64, 512, 4096, 8192}) {
        int iters = (M >= 4096) ? 1 : ((M >= 512) ? 2 : 8);
        uint32_t* qp = (uint32_t*)eng.q_pos_buf.cpu_ptr;
        uint32_t* ws = (uint32_t*)eng.win_slot_buf.cpu_ptr;
        for (int i = 0; i < M; ++i) { qp[i] = 256 + i; ws[i] = (256 + i) % WIN_CAP; }
        int32_t* tids = (int32_t*)eng.topk_ids_buf.cpu_ptr;
        float*   tw   = (float*)eng.topk_w_buf.cpu_ptr;
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < TOP_K; ++k) {
                tids[m * TOP_K + k] = (m * 4 + k * 7) % N_EXPERTS; // realistic ~24 unique for M=6!
                tw[m * TOP_K + k] = 0.25f;
            }
        int32_t* ci = (int32_t*)eng.ci_buf.cpu_ptr;
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < 512; ++k) ci[m * 512 + k] = (k < 128) ? k : -1;

        const auto& blk = eng.W.layers[2];
        double t_hc = time_cb(eng, iters, [&]() {
            for (int l = 0; l < 40; ++l) {
                const auto& b = eng.W.layers[l];
                eng.enc_hc_mixes(eng.h_buf[0].gpu_addr, b.hc_attn_fn, b.hc_attn_scale, b.hc_attn_base,
                                 eng.pre_buf[1].gpu_addr, eng.post_buf.gpu_addr, eng.comb_buf.gpu_addr, M);
                mm_enc_barrier(eng.ctx);
                eng.enc_hc_mixes(eng.h_buf[0].gpu_addr, b.hc_ffn_fn, b.hc_ffn_scale, b.hc_ffn_base,
                                 eng.pre_buf[1].gpu_addr, eng.post_buf.gpu_addr, eng.comb_buf.gpu_addr, M);
                mm_enc_barrier(eng.ctx);
            }
        });
        double t_qkv = time_cb(eng, iters, [&]() {
            for (int l = 0; l < 40; ++l) {
                const auto& b = eng.W.layers[l];
                eng.enc_mxfp8_pair(eng.x_q_buf.gpu_addr,
                                   b.wq_a, eng.qa_buf.gpu_addr, Q_LORA_RANK,
                                   b.wkv,  eng.kvi_buf.gpu_addr, HEAD_DIM, M, H_DIM);
                mm_enc_barrier(eng.ctx);
                eng.enc_mxfp8(eng.qr_q_buf.gpu_addr, b.wq_b, eng.q_buf.gpu_addr, M, N_HEADS * HEAD_DIM, Q_LORA_RANK);
                mm_enc_barrier(eng.ctx);
            }
        });
        double t_csa2 = time_cb(eng, iters, [&]() {
            for (int l = 0; l < 40; ++l) {
                uint32_t w_s = 128, c_s = (l >= 2) ? 128u : 0u;
                if (M <= 32) {
                    uint32_t tot_k = w_s + c_s;
                    uint32_t ns = std::min(10u, std::max(1u, (tot_k + 63u) / 64u));
                    mm_enc_set_pipeline(eng.ctx, eng.p_csa2_splitk);
                    CSA2AttnParams p{(uint32_t)M, w_s, c_s, WIN_CAP, 128u, ns, 0u, 1.0f / std::sqrt(512.0f)};
                    mm_argtable_set_addr(eng.at, 0, eng.q_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, sl.kv_win[l].gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, sl.kv_comp[0].gpu_addr);
                    mm_argtable_set_addr(eng.at, 3, eng.q_pos_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 4, eng.ci_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 5, eng.attn_partial_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 6, mm_push_constants(eng.ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 16u, (uint32_t)M, ns, 128, 1, 1);
                    mm_enc_barrier(eng.ctx);

                    mm_enc_set_pipeline(eng.ctx, eng.p_csa2_merge);
                    CSA2MergeParams mp{(uint32_t)M, 0u, ns};
                    mm_argtable_set_addr(eng.at, 0, eng.attn_partial_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, eng.W.layers[l].attn_sink.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, eng.step_cos_c.gpu_addr);
                    mm_argtable_set_addr(eng.at, 3, eng.step_sin_c.gpu_addr);
                    mm_argtable_set_addr(eng.at, 4, eng.attn_out_q.gpu_addr);
                    mm_argtable_set_addr(eng.at, 5, mm_push_constants(eng.ctx, &mp, sizeof(mp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 256u, (uint32_t)M, 1, 128, 1, 1);
                    mm_enc_barrier(eng.ctx);
                } else {
                    uint32_t wn = (uint32_t)std::min(WIN_CAP, M + 128);
                    mm_enc_set_pipeline(eng.ctx, eng.p_deq_kv_win);
                    DequantKVParams dp{wn, 128u, (uint32_t)WIN_CAP};
                    mm_argtable_set_addr(eng.at, 0, sl.kv_win[l].gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, eng.kv_win_bf16.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, mm_push_constants(eng.ctx, &dp, sizeof(dp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 1u, wn, 1, 128, 1, 1);
                    if (l == 2) {
                        mm_enc_set_pipeline(eng.ctx, eng.p_deq_kv_comp);
                        DequantKVParams cp{128u, 0u, 0u};
                        mm_argtable_set_addr(eng.at, 0, sl.kv_comp[0].gpu_addr);
                        mm_argtable_set_addr(eng.at, 1, eng.kv_comp_bf16.gpu_addr);
                        mm_argtable_set_addr(eng.at, 2, mm_push_constants(eng.ctx, &cp, sizeof(cp)));
                        mm_enc_set_argtable(eng.ctx, eng.at);
                        mm_enc_dispatch_tg(eng.ctx, 1u, 128u, 1, 128, 1, 1);
                    }
                    mm_enc_barrier(eng.ctx);

                    mm_enc_set_pipeline(eng.ctx, eng.p_csa2_flash_nax);
                    CSA2NaxParams p{(uint32_t)M, 0u, w_s, c_s, WIN_CAP, 128u, 1u, 0u, 1.0f / std::sqrt(512.0f)};
                    mm_argtable_set_addr(eng.at, 0, eng.q_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, eng.kv_win_bf16.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, eng.kv_comp_bf16.gpu_addr);
                    mm_argtable_set_addr(eng.at, 3, eng.q_pos_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 4, eng.ci_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 5, eng.W.layers[l].attn_sink.gpu_addr);
                    mm_argtable_set_addr(eng.at, 6, eng.step_cos_c.gpu_addr);
                    mm_argtable_set_addr(eng.at, 7, eng.step_sin_c.gpu_addr);
                    mm_argtable_set_addr(eng.at, 8, eng.attn_out_q.gpu_addr);
                    mm_argtable_set_addr(eng.at, 9, sl.kv_comp[0].gpu_addr);
                    mm_argtable_set_addr(eng.at, 10, mm_push_constants(eng.ctx, &p, sizeof(p)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 2u, (uint32_t)M, 1, 256, 1, 1);
                    mm_enc_barrier(eng.ctx);
                }
            }
        });
        double t_wo = time_cb(eng, iters, [&]() {
            for (int l = 0; l < 40; ++l) {
                const auto& b = eng.W.layers[l];
                eng.enc_woa_quant(eng.attn_out_q.gpu_addr, b.wo_a_mx, eng.woa_out_q.gpu_addr, M);
                eng.enc_mxfp8(eng.woa_out_q.gpu_addr, b.wo_b, eng.wob_out.gpu_addr, M, H_DIM, O_TOTAL);
                mm_enc_barrier(eng.ctx);
            }
        });
        double t_shared = time_cb(eng, iters, [&]() {
            for (int l = 0; l < 40; ++l) {
                const auto& b = eng.W.layers[l];
                eng.enc_mxfp8_pair(eng.x_q_buf.gpu_addr,
                                   b.shared_w1, eng.shared_inter_buf.gpu_addr, MOE_INTER,
                                   b.shared_w3, eng.shared_up_buf.gpu_addr,    MOE_INTER, M, H_DIM);
                mm_enc_barrier(eng.ctx);
                eng.enc_mxfp8(eng.shared_inter_buf.gpu_addr, b.shared_w2, eng.shared_out_buf.gpu_addr, M, H_DIM, MOE_INTER);
                mm_enc_barrier(eng.ctx);
            }
        });
        double t_moe = time_cb(eng, iters, [&]() {
            for (int l = 0; l < 40; ++l) {
                const auto& b = eng.W.layers[l];
                if (M <= 64) {
                    mm_enc_set_pipeline(eng.ctx, eng.p_moe_group_wide);
                    MoEGroupParams gp{(uint32_t)M, TOP_K, N_EXPERTS, MOE_INTER / 32u, H_DIM / 8u, ROUTE_SCALE};
                    mm_argtable_set_addr(eng.at, 0, eng.topk_ids_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, eng.n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, eng.uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 3, eng.uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 4, eng.uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 5, eng.pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 6, eng.pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 7, eng.indirect_w13_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 8, eng.indirect_w2_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 9, mm_push_constants(eng.ctx, &gp, sizeof(gp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(eng.ctx);

                    mm_enc_set_pipeline(eng.ctx, (M == 1) ? eng.p_moe_w13_b1 : eng.p_moe_w13_c);
                    MoEMxFP4Params p13{(uint32_t)M, TOP_K, MOE_INTER, H_DIM, SWIGLU_LIMIT};
                    mm_argtable_set_addr(eng.at, 0, eng.x_q_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, b.experts_w1.w.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, b.experts_w1.s.gpu_addr);
                    mm_argtable_set_addr(eng.at, 3, b.experts_w3.w.gpu_addr);
                    mm_argtable_set_addr(eng.at, 4, b.experts_w3.s.gpu_addr);
                    mm_argtable_set_addr(eng.at, 5, eng.topk_w_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 6, eng.n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 7, eng.uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 8, eng.uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 9, eng.uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 10, eng.pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 11, eng.pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 12, eng.moe_inter_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 13, mm_push_constants(eng.ctx, &p13, sizeof(p13)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg_indirect(eng.ctx, eng.indirect_w13_buf.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(eng.ctx);

                    mm_enc_set_pipeline(eng.ctx, (M == 1) ? eng.p_moe_w2_b1 : eng.p_moe_w2_c);
                    MoEMxFP4Params p2{(uint32_t)M, TOP_K, H_DIM, MOE_INTER, 0.0f};
                    mm_argtable_set_addr(eng.at, 0, eng.moe_inter_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, b.experts_w2.w.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, b.experts_w2.s.gpu_addr);
                    mm_argtable_set_addr(eng.at, 3, eng.n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 4, eng.uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 5, eng.uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 6, eng.uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 7, eng.pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 8, eng.pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 9, eng.moe_routed_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 10, mm_push_constants(eng.ctx, &p2, sizeof(p2)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg_indirect(eng.ctx, eng.indirect_w2_buf.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(eng.ctx);
                } else {
                    uint32_t nt13 = MOE_INTER / 64u, nt2 = H_DIM / 64u;
                    mm_enc_set_pipeline(eng.ctx, eng.p_moe_build_bkt);
                    MoEBucketBuildParams bp{(uint32_t)M, TOP_K, N_EXPERTS, nt13 * 2u, nt2};
                    mm_argtable_set_addr(eng.at, 0, eng.topk_ids_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, eng.uniq_exp_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, eng.uniq_start_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 3, eng.uniq_cnt_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 4, eng.pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 5, eng.pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 6, eng.indirect_w13_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 7, eng.indirect_w2_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 8, eng.n_uniq_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 9, eng.moe_inv_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 10, mm_push_constants(eng.ctx, &bp, sizeof(bp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(eng.ctx);

                    mm_enc_set_pipeline(eng.ctx, eng.p_moe_gather_h);
                    MoEGatherParams gp{(uint32_t)(M * TOP_K), H_DIM};
                    mm_argtable_set_addr(eng.at, 0, eng.x_q_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, eng.pair_tok_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, eng.moe_x_sorted_h.gpu_addr);
                    mm_argtable_set_addr(eng.at, 3, mm_push_constants(eng.ctx, &gp, sizeof(gp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, (H_DIM / 4u + 31u) / 32u, ((uint32_t)(M * TOP_K) + 3u) / 4u, 1, 32, 4, 1);
                    mm_enc_barrier(eng.ctx);

                    MMPipeline* bkt_psos[4] = {eng.p_moe_sg_nax_16, eng.p_moe_sg_nax_32, eng.p_moe_sg_nax_64, eng.p_moe_sg_nax_128};
                    uint32_t    bkt_tg[4]   = {128u, 128u, 128u, 128u};
                    MoESgNaxParams p13{MOE_INTER, H_DIM, 1u, nt13, 0u};
                    uint64_t p13_a = mm_push_constants(eng.ctx, &p13, sizeof(p13));
                    for (int bkt = 3; bkt >= 0; --bkt) {
                        mm_enc_set_pipeline(eng.ctx, bkt_psos[bkt]);
                        mm_argtable_set_addr(eng.at, 0, eng.moe_x_sorted_h.gpu_addr);
                        mm_argtable_set_addr(eng.at, 1, b.experts_w1.w.gpu_addr);
                        mm_argtable_set_addr(eng.at, 2, b.experts_w1.s.gpu_addr);
                        mm_argtable_set_addr(eng.at, 3, b.experts_w3.w.gpu_addr);
                        mm_argtable_set_addr(eng.at, 4, b.experts_w3.s.gpu_addr);
                        mm_argtable_set_addr(eng.at, 5, eng.uniq_exp_buf.gpu_addr   + (size_t)bkt * 1024u * 4u);
                        mm_argtable_set_addr(eng.at, 6, eng.uniq_start_buf.gpu_addr + (size_t)bkt * 1024u * 4u);
                        mm_argtable_set_addr(eng.at, 7, eng.uniq_cnt_buf.gpu_addr   + (size_t)bkt * 1024u * 4u);
                        mm_argtable_set_addr(eng.at, 8, eng.pair_slot_buf.gpu_addr);
                        mm_argtable_set_addr(eng.at, 9, eng.moe_gate_buf.gpu_addr);
                        mm_argtable_set_addr(eng.at, 10, eng.moe_up_buf.gpu_addr);
                        mm_argtable_set_addr(eng.at, 11, eng.n_uniq_buf.gpu_addr + (size_t)bkt * 4u);
                        mm_argtable_set_addr(eng.at, 12, p13_a);
                        mm_enc_set_argtable(eng.ctx, eng.at);
                        mm_enc_dispatch_tg_indirect(eng.ctx, eng.indirect_w13_buf.gpu_addr + (size_t)bkt * 16u, bkt_tg[bkt], 1, 1);
                    }
                    mm_enc_barrier(eng.ctx);

                    mm_enc_set_pipeline(eng.ctx, eng.p_swiglu_sorted_h);
                    SwiGLUSortedParams sp{(uint32_t)(M * TOP_K), MOE_INTER, SWIGLU_LIMIT};
                    mm_argtable_set_addr(eng.at, 0, eng.moe_gate_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, eng.moe_up_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, eng.topk_w_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 3, eng.pair_slot_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 4, eng.moe_inter_buf.gpu_addr);
                    mm_argtable_set_addr(eng.at, 5, mm_push_constants(eng.ctx, &sp, sizeof(sp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, ((uint32_t)(M * TOP_K) * MOE_INTER + 255u) / 256u, 1, 1, 256, 1, 1);
                    mm_enc_barrier(eng.ctx);

                    MoESgNaxParams p2{H_DIM, MOE_INTER, 0u, 0u, 0u};
                    uint64_t p2_a = mm_push_constants(eng.ctx, &p2, sizeof(p2));
                    for (int bkt = 3; bkt >= 0; --bkt) {
                        mm_enc_set_pipeline(eng.ctx, bkt_psos[bkt]);
                        mm_argtable_set_addr(eng.at, 0, eng.moe_inter_buf.gpu_addr);
                        mm_argtable_set_addr(eng.at, 1, b.experts_w2.w.gpu_addr);
                        mm_argtable_set_addr(eng.at, 2, b.experts_w2.s.gpu_addr);
                        mm_argtable_set_addr(eng.at, 3, b.experts_w2.w.gpu_addr);
                        mm_argtable_set_addr(eng.at, 4, b.experts_w2.s.gpu_addr);
                        mm_argtable_set_addr(eng.at, 5, eng.uniq_exp_buf.gpu_addr   + (size_t)bkt * 1024u * 4u);
                        mm_argtable_set_addr(eng.at, 6, eng.uniq_start_buf.gpu_addr + (size_t)bkt * 1024u * 4u);
                        mm_argtable_set_addr(eng.at, 7, eng.uniq_cnt_buf.gpu_addr   + (size_t)bkt * 1024u * 4u);
                        mm_argtable_set_addr(eng.at, 8, eng.pair_slot_buf.gpu_addr);
                        mm_argtable_set_addr(eng.at, 9, eng.moe_routed_buf.gpu_addr);
                        mm_argtable_set_addr(eng.at, 10, eng.moe_routed_buf.gpu_addr);
                        mm_argtable_set_addr(eng.at, 11, eng.n_uniq_buf.gpu_addr + (size_t)bkt * 4u);
                        mm_argtable_set_addr(eng.at, 12, p2_a);
                        mm_enc_set_argtable(eng.ctx, eng.at);
                        mm_enc_dispatch_tg_indirect(eng.ctx, eng.indirect_w2_buf.gpu_addr + (size_t)bkt * 16u, bkt_tg[bkt], 1, 1);
                    }
                    mm_enc_barrier(eng.ctx);
                }
            }
        });
        double t_head = time_cb(eng, iters, [&]() {
            int rows = (M <= 32) ? M : 1;
            eng.enc_bf16(eng.final_h_buf.gpu_addr, eng.W.lm_head.gpu_addr, eng.logits_buf.gpu_addr, rows, VOCAB_SIZE, H_DIM, 1u, 1.0f);
        });
        double tot = t_hc + t_qkv + t_csa2 + t_wo + t_shared + t_moe + t_head;
        printf("[PROFILE M=%4d] hc=%.2f | qkv=%.2f | csa2=%.2f | wo=%.2f | shared=%.2f | moe=%.2f | head=%.2f | SUM=%.2f ms (%.0f tok/s full40, %.0f tok/s CED21)\n",
               M, t_hc, t_qkv, t_csa2, t_wo, t_shared, t_moe, t_head, tot,
               M * 1000.0 / tot, M * 1000.0 / (tot * 21.0 / 40.0));
    }
    return 0;
}

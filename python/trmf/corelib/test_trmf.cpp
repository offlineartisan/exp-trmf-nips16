#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "trmf.cpp"

static uint64_t next_u64(uint64_t &state) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 2685821657736338717ULL;
}

static double next_uniform(uint64_t &state, double lo, double hi) {
    double u = (next_u64(state) >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * u;
}

// Independent extended-precision reference for arr_base_IX (Hv, grad, fun)
static void ref_arr_base_ld(
        size_t m, size_t k,
        const std::vector<uint32_t>& lags,
        const dmat_t& lag_val,
        const std::vector<ValueType>& S,
        double lambdaI, double lambdaAR,
        std::vector<long double>& HS_ref,
        long double& fun_ref) {
    const size_t L = lags.size();
    HS_ref.resize(m * k);
    long double dot_ss = 0.0L;
    for(size_t p = 0; p < m * k; p++) {
        long double sv = static_cast<long double>(S[p]);
        HS_ref[p] = static_cast<long double>(lambdaI) * sv;
        dot_ss += sv * sv;
    }
    fun_ref = (lambdaI > 0.0) ? (0.5L * static_cast<long double>(lambdaI) * dot_ss) : 0.0L;
    if(L > 0 && lambdaAR > 0.0) {
        const size_t midx = lags.back();
        long double ar_val = 0.0L;
        for(size_t t = 0; t < k; t++) {
            for(size_t i = midx; i < m; i++) {
                long double res = static_cast<long double>(S[i * k + t]);
                for(size_t l = 0; l < L; l++) {
                    long double lv = static_cast<long double>(lag_val.at(l, t));
                    res -= lv * static_cast<long double>(S[(i - lags[l]) * k + t]);
                }
                ar_val += res * res;
                long double sc = static_cast<long double>(lambdaAR) * res;
                HS_ref[i * k + t] += sc;
                for(size_t l = 0; l < L; l++) {
                    long double lv = static_cast<long double>(lag_val.at(l, t));
                    HS_ref[(i - lags[l]) * k + t] -= sc * lv;
                }
            }
        }
        fun_ref += 0.5L * static_cast<long double>(lambdaAR) * ar_val;
    }
}

// Independent extended-precision Cholesky solver for l2r_autoregressive_solver reference
static void ref_solve_spd_ld(std::vector<long double>& A, std::vector<long double>& b, size_t n) {
    // Cholesky A = L * L^T
    std::vector<long double> L(n * n, 0.0L);
    for(size_t i = 0; i < n; i++) {
        for(size_t j = 0; j <= i; j++) {
            long double sum = A[i * n + j];
            for(size_t p = 0; p < j; p++) sum -= L[i * n + p] * L[j * n + p];
            if(i == j) L[i * n + j] = std::sqrt(sum);
            else L[i * n + j] = sum / L[j * n + j];
        }
    }
    // Forward substitution L * z = b
    for(size_t i = 0; i < n; i++) {
        long double sum = b[i];
        for(size_t p = 0; p < i; p++) sum -= L[i * n + p] * b[p];
        b[i] = sum / L[i * n + i];
    }
    // Backward substitution L^T * x = z
    for(size_t ii = n; ii > 0; ii--) {
        size_t i = ii - 1;
        long double sum = b[i];
        for(size_t p = i + 1; p < n; p++) sum -= L[p * n + i] * b[p];
        b[i] = sum / L[i * n + i];
    }
}

static bool test_arr_case(
        const char* name, size_t m, size_t k,
        const std::vector<uint32_t>& lags,
        double lambdaI, double lambdaAR,
        major_t lv_major, int threads) {
    omp_set_num_threads(threads);
    const size_t L = lags.size();
    uint64_t st = 0x1020304050607080ULL ^ (m * 131 + k * 29 + L * 7 + (lv_major == ROWMAJOR ? 1 : 0));

    std::vector<ValueType> S(m * k), HS(m * k), G(m * k);
    for(size_t i = 0; i < m * k; i++) S[i] = static_cast<ValueType>(next_uniform(st, -2.0, 2.0));

    dmat_t lag_val(L, k, lv_major);
    for(size_t l = 0; l < L; l++) {
        for(size_t t = 0; t < k; t++) {
            lag_val.at(l, t) = static_cast<ValueType>(next_uniform(st, -0.2, 0.2));
        }
    }

    dmat_t Y_dummy(m, 1, ROWMAJOR);
    dmat_t H_dummy(1, k, ROWMAJOR);
    ivec_t lag_set_v(L, const_cast<uint32_t*>(lags.data()));
    arr_prob_t prob(&Y_dummy, &H_dummy, &lag_set_v, &lag_val);
    arr_param_t param;
    param.lambdaI = lambdaI;
    param.lambdaAR = lambdaAR;
    param.threads = threads;

    arr_base_IX<ValueType> op(&prob, &param);
    op.Hv(S.data(), HS.data());
    op.grad(S.data(), G.data());
    double fv = op.fun(S.data());

    std::vector<long double> HS_ref;
    long double fun_ref = 0.0L;
    ref_arr_base_ld(m, k, lags, lag_val, S, lambdaI, lambdaAR, HS_ref, fun_ref);

    const double tol_hv = (sizeof(ValueType) == 4) ? 1e-2 : 1e-9;
    const double tol_fun = (sizeof(ValueType) == 4) ? 1e-1 : 1e-6;
    double max_hv = 0.0, max_g_diff = 0.0;
    for(size_t i = 0; i < m * k; i++) {
        double e = std::fabs(static_cast<double>(HS[i]) - static_cast<double>(HS_ref[i]));
        if(e > max_hv) max_hv = e;
        double gd = std::fabs(static_cast<double>(HS[i]) - static_cast<double>(G[i]));
        if(gd > max_g_diff) max_g_diff = gd;
        if(!std::isfinite(HS[i]) || !std::isfinite(G[i])) {
            fprintf(stderr, "FAIL %s: non-finite output at %zu\n", name, i);
            return false;
        }
    }
    double fun_err = std::fabs(fv - static_cast<double>(fun_ref));
    if(max_hv > tol_hv || max_g_diff > 0.0 || fun_err > tol_fun || !std::isfinite(fv)) {
        fprintf(stderr, "FAIL %s: max_hv=%.3e (tol=%.1e) g_diff=%.3e fun_err=%.3e (tol=%.1e)\n",
                name, max_hv, tol_hv, max_g_diff, fun_err, tol_fun);
        return false;
    }
    return true;
}

static bool test_ar_solver_case(
        const char* name, size_t m, size_t k,
        const std::vector<uint32_t>& lags,
        double lambda, major_t t_major, int threads) {
    omp_set_num_threads(threads);
    const size_t L = lags.size();
    uint64_t st = 0x9988776655443322ULL ^ (m * 17 + k * 41 + L * 13 + (t_major == COLMAJOR ? 3 : 0));

    dmat_t T(m, k, t_major);
    for(size_t i = 0; i < m; i++) {
        for(size_t t = 0; t < k; t++) {
            T.at(i, t) = static_cast<ValueType>(next_uniform(st, -1.5, 1.5));
        }
    }
    ivec_t lag_set_v(L, const_cast<uint32_t*>(lags.data()));
    dmat_t lag_val(L, k, COLMAJOR);
    for(size_t l = 0; l < L; l++) {
        for(size_t t = 0; t < k; t++) {
            lag_val.at(l, t) = static_cast<ValueType>(0.12345);
        }
    }

    l2r_autoregressive_solver<ValueType> solver(T, lag_set_v, static_cast<ValueType>(lambda));
    solver.solve(lag_val);

    if(L == 0) return true;
    const size_t start = lags.back();
    const double tol = (sizeof(ValueType) == 4) ? 1e-3 : 1e-10;
    double max_err = 0.0;
    for(size_t t = 0; t < k; t++) {
        std::vector<long double> A(L * L, 0.0L), b(L, 0.0L);
        for(size_t i = 0; i < L; i++) {
            long double bi = 0.0L;
            for(size_t r = start; r < m; r++) {
                bi += static_cast<long double>(T.at(r, t)) * static_cast<long double>(T.at(r - lags[i], t));
            }
            b[i] = bi;
            for(size_t j = i; j < L; j++) {
                long double hij = 0.0L;
                for(size_t r = start; r < m; r++) {
                    hij += static_cast<long double>(T.at(r - lags[i], t)) * static_cast<long double>(T.at(r - lags[j], t));
                }
                A[i * L + j] = hij;
                A[j * L + i] = hij;
            }
            A[i * L + i] += static_cast<long double>(lambda);
        }
        ref_solve_spd_ld(A, b, L);
        for(size_t i = 0; i < L; i++) {
            double got = static_cast<double>(lag_val.at(i, t));
            double exp = static_cast<double>(b[i]);
            if(!std::isfinite(got)) {
                fprintf(stderr, "FAIL %s: non-finite lag_val(%zu,%zu)\n", name, i, t);
                return false;
            }
            double e = std::fabs(got - exp);
            if(e > max_err) max_err = e;
        }
    }
    if(max_err > tol) {
        fprintf(stderr, "FAIL %s: max_err=%.3e (tol=%.1e)\n", name, max_err, tol);
        return false;
    }
    return true;
}

static bool test_end_to_end_train() {
    // Small dense + sparse end-to-end training check, threads=1 vs threads=4
    const size_t m = 128, n = 32, k = 11;
    std::vector<uint32_t> lags = {1, 2, 3, 7, 14};
    const size_t L = lags.size();
    uint64_t st = 0x55aa55aa11223344ULL;
    std::vector<ValueType> Y(m * n), W0(m * k), H0(n * k), LV0(L * k);
    for(size_t i = 0; i < m * n; i++) Y[i] = static_cast<ValueType>(next_uniform(st, -2.0, 2.0));
    for(size_t i = 0; i < m * k; i++) W0[i] = static_cast<ValueType>(next_uniform(st, 0.0, 1.0));
    for(size_t i = 0; i < n * k; i++) H0[i] = static_cast<ValueType>(next_uniform(st, 0.0, 1.0));
    for(size_t i = 0; i < L * k; i++) LV0[i] = static_cast<ValueType>(next_uniform(st, -0.1, 0.1));

    auto run_with_threads = [&](int th, std::vector<ValueType>& W, std::vector<ValueType>& H, std::vector<ValueType>& LV) {
        W = W0; H = H0; LV = LV0;
        PyMatrix pyY{}, pyW{}, pyH{}, pyLV{};
        pyY.rows = m; pyY.cols = n; pyY.nnz = m * n; pyY.val = Y.data(); pyY.type = DENSE_ROWMAJOR;
        pyW.rows = m; pyW.cols = k; pyW.nnz = m * k; pyW.val = W.data(); pyW.type = DENSE_ROWMAJOR;
        pyH.rows = n; pyH.cols = k; pyH.nnz = n * k; pyH.val = H.data(); pyH.type = DENSE_ROWMAJOR;
        pyLV.rows = L; pyLV.cols = k; pyLV.nnz = L * k; pyLV.val = LV.data(); pyLV.type = DENSE_COLMAJOR;
        c_trmf_train(&pyY, lags.data(), static_cast<uint32_t>(L), &pyW, &pyH, &pyLV,
                     1, 0.5, 50.0, 1.0, 6, 1, 1, 2, th, 0, 0);
    };

    std::vector<ValueType> W1, H1, LV1, W4, H4, LV4;
    run_with_threads(1, W1, H1, LV1);
    run_with_threads(4, W4, H4, LV4);

    const double tol = (sizeof(ValueType) == 4) ? 1e-3 : 1e-9;
    for(size_t i = 0; i < W1.size(); i++) {
        if(!std::isfinite(W1[i]) || !std::isfinite(W4[i]) ||
           std::fabs(static_cast<double>(W1[i]) - static_cast<double>(W4[i])) > tol) {
            fprintf(stderr, "FAIL e2e threads W mismatch at %zu: %.9g vs %.9g\n", i, (double)W1[i], (double)W4[i]);
            return false;
        }
    }
    for(size_t i = 0; i < LV1.size(); i++) {
        if(!std::isfinite(LV1[i]) || !std::isfinite(LV4[i]) ||
           std::fabs(static_cast<double>(LV1[i]) - static_cast<double>(LV4[i])) > tol) {
            fprintf(stderr, "FAIL e2e threads LV mismatch at %zu: %.9g vs %.9g\n", i, (double)LV1[i], (double)LV4[i]);
            return false;
        }
    }
    return true;
}

int main() {
    std::vector<uint32_t> lags48;
    for(uint32_t l = 1; l <= 24; l++) lags48.push_back(l);
    for(uint32_t l = 168; l < 192; l++) lags48.push_back(l);

    bool ok = true;
    // arr_base_IX tests covering block8, tail (1..7), exact multiples (8, 16, 40), non-multiples (5, 7, 9, 13, 60),
    // row-major & col-major lag_val, lambdaAR=0, empty lags, midx>=m, single & multi-threaded
    ok &= test_arr_case("k1_L1", 32, 1, {1}, 0.5, 125.0, COLMAJOR, 1);
    ok &= test_arr_case("k5_L3_tail", 64, 5, {1, 3, 7}, 0.5, 125.0, COLMAJOR, 1);
    ok &= test_arr_case("k7_L3_tail", 64, 7, {1, 2, 7}, 0.5, 125.0, COLMAJOR, 2);
    ok &= test_arr_case("k8_exact", 64, 8, {1, 2, 4, 8}, 0.5, 125.0, COLMAJOR, 1);
    ok &= test_arr_case("k9_blk_plus_tail", 64, 9, {1, 2, 5, 9}, 0.5, 125.0, COLMAJOR, 2);
    ok &= test_arr_case("k13_rowmajor_lv", 64, 13, {1, 3, 6}, 0.5, 125.0, ROWMAJOR, 1);
    ok &= test_arr_case("k13_zero_ar", 64, 13, {1, 2, 5}, 0.5, 0.0, COLMAJOR, 1);
    ok &= test_arr_case("k13_zero_i", 64, 13, {1, 2, 5}, 0.0, 125.0, COLMAJOR, 1);
    ok &= test_arr_case("k12_midx_eq_m", 10, 12, {1, 5, 10}, 0.5, 125.0, COLMAJOR, 1);
    ok &= test_arr_case("k12_midx_plus1", 11, 12, {1, 5, 10}, 0.5, 125.0, COLMAJOR, 1);
    ok &= test_arr_case("k12_empty_lags", 32, 12, {}, 0.5, 125.0, COLMAJOR, 1);
    ok &= test_arr_case("k40_L48_1t", 300, 40, lags48, 0.5, 125.0, COLMAJOR, 1);
    ok &= test_arr_case("k40_L48_4t", 300, 40, lags48, 0.5, 125.0, COLMAJOR, 4);
    ok &= test_arr_case("k60_L48_1t", 300, 60, lags48, 0.5, 125.0, COLMAJOR, 1);

    // l2r_autoregressive_solver tests covering scalar (<4) and BLAS dgemm (>=4) thresholds,
    // ROWMAJOR & COLMAJOR T, midx>=m, empty lags, 1t & 4t
    ok &= test_ar_solver_case("ar_L1", 64, 5, {1}, 1.0, ROWMAJOR, 1);
    ok &= test_ar_solver_case("ar_L3_scalar", 64, 7, {1, 2, 7}, 2.0, ROWMAJOR, 1);
    ok &= test_ar_solver_case("ar_L4_blas", 64, 9, {1, 2, 4, 8}, 2.0, ROWMAJOR, 1);
    ok &= test_ar_solver_case("ar_L4_colmajor_T", 64, 9, {1, 2, 4, 8}, 2.0, COLMAJOR, 1);
    ok &= test_ar_solver_case("ar_L48_blas_1t", 300, 20, lags48, 2.0, ROWMAJOR, 1);
    ok &= test_ar_solver_case("ar_L48_blas_4t", 300, 20, lags48, 2.0, ROWMAJOR, 4);
    ok &= test_ar_solver_case("ar_L4_neff0", 8, 5, {1, 2, 4, 8}, 2.0, ROWMAJOR, 1);
    ok &= test_ar_solver_case("ar_empty", 32, 5, {}, 2.0, ROWMAJOR, 1);

    // End-to-end c_trmf_train consistency across thread counts
    ok &= test_end_to_end_train();

    if(!ok) {
        fprintf(stderr, "SOME TESTS FAILED\n");
        return 1;
    }
    printf("ALL TESTS PASSED (ValueType size=%zu)\n", sizeof(ValueType));
    return 0;
}

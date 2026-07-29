#include "spmv.h"
#include <sys/prctl.h>


void mult_csr_base(struct csr *csr, float *x, float *y)
{
    for (int k = 0; k < csr->rows; k++) {
        float s = 0.0;
        for (int l = csr->i[k]; l < csr->i[k + 1]; l++) {
            s += x[csr->j[l]] * csr->A[l];
        }
        y[k] = s;
    }
}

void mult_csr_autovec(struct csr *csr, float *x, float *y)
{
    for (int k = 0; k < csr->rows; k++) {
        float s = 0.0;
        #pragma omp simd
        for (int l = csr->i[k]; l < csr->i[k + 1]; l++) {
            s += x[csr->j[l]] * csr->A[l];
        }
        y[k] = s;
    }
}

#if defined(RVV1_M2_256)

#include <riscv_vector.h>

void mult_csr(struct csr *csr, double *x, double *y) {

  size_t nrows = csr->rows;
  uint32_t *row_ptrs = (uint32_t *)csr->i;
  uint32_t *col_idx  = (uint32_t *)csr->j;
  double *vals = csr->A;
  
  vuint32m1_t  v_idx;

  vfloat64m2_t vx,vprod,vval;
  vfloat64m1_t vsum;

  for (size_t i = 0; i < nrows; ++i) {
    uint32_t start = row_ptrs[i];
    uint32_t end  = row_ptrs[i + 1];

    uint32_t j = start;

    vprod  = __riscv_vfmv_v_f_f64m2(0.0, 8);
    vsum   = __riscv_vfmv_v_f_f64m1(0.0, 1);

    while (j < end) {
      int32_t vl = __riscv_vsetvl_e64m2(end - j);

      vval = __riscv_vle64_v_f64m2(&vals[j], vl);

      v_idx = __riscv_vle32_v_u32m1(&col_idx[j], vl);
      v_idx = __riscv_vsll_vx_u32m1(v_idx, 3, vl);
      vx = __riscv_vloxei32_v_f64m2(x, v_idx, vl);

      vprod = __riscv_vfmacc_vv_f64m2(vprod, vval, vx, vl);

      j += vl;
    }

    int32_t vlr = __riscv_vsetvl_e64m2(nrows);
    vsum = __riscv_vfredusum_vs_f64m2_f64m1(vprod, vsum, vlr);
    y[i] = __riscv_vfmv_f_s_f64m1_f64(vsum);
  }

}


#elif defined(NEON)

#include <arm_neon.h>

void mult_csr(struct csr *csr, double *x, double *y)
{
    int k;
    for (int row = 0; row < csr->rows; ++row) {
        float64x2_t sum = vdupq_n_f64(0.0f);
        for (k = csr->i[row]; k < csr->i[row + 1] - 1; k+=2) {
            float64x2_t val        = vld1q_f64(&csr->A[k]);
	    //Manual gather
            float64x2_t b_vals_vec = {x[csr->j[k]], x[csr->j[k+1]]};
            sum                    = vfmaq_f64(sum, val, b_vals_vec);
        }
        y[row] = sum[0] + sum[1];
        if (k < csr->i[row + 1]) {
	  y[row] += csr->A[k] * x[csr->j[k]];
	}
    }
}

#elif defined(SVE_128) | defined(SVE_256)
#include <arm_sve.h>
#include <arm_bf16.h>


void mult_csr(struct csr *csr, float *x, float *y)
{

	    //for (int k = 0; k < csr->rows; k++) {
        //float s = 0.0;
        //for (int l = csr->i[k]; l < csr->i[k + 1]; l++) {
            //s += x[csr->j[l]] * csr->A[l];
        //}
        //y[k] = s;
    //}
    const svbool_t true_vec = svptrue_b32();
    const svfloat32_t zeros = svdup_n_f32(0);
    
    svbool_t pgbf16 = svptrue_b64();
    svbool_t pgfp32 = svptrue_b32();

	    svfloat32_t vfp32_lo, vfp32_hi;
    int k;
    float s;
    for (int row = 0; row < csr->rows; ++row) {
        svfloat32_t sum = zeros;

	if (csr->i[row + 1] - csr->i[row] >= 8) {
            for (k = csr->i[row]; k < csr->i[row + 1] - 7; k += 8) {
	        //          *-* BF16 Manipulation *-*
                svbfloat16_t vbf16 = svld1(pgbf16, &csr->A[k]); //Load 8 bf16 (vlen=128 bits)
    
	        svuint16_t    vu16 = svreinterpret_u16_bf16(vbf16);
                svuint32_t u32_lo  = svunpklo_u32(vu16);
                svuint32_t u32_hi  = svunpkhi_u32(vu16);
    
                svfloat32_t vfp32_lo = svreinterpret_f32_u32(u32_lo);
                svfloat32_t vfp32_hi = svreinterpret_f32_u32(u32_hi);
	        //          *-* ----------------- *-*  
    
	        svint32_t col_lo = svld1_s32(pgfp32, &csr->j[k]);
	        svint32_t col_hi = svld1_s32(pgfp32, &csr->j[k+4]);
    //
                svfloat32_t bv_lo = svld1_gather_index(pgfp32, x, col_lo);
                svfloat32_t bv_hi = svld1_gather_index(pgfp32, x, col_hi);
    //
                sum  = svmla_m(pgfp32, sum, vfp32_lo, bv_lo);
                sum  = svmla_m(pgfp32, sum, vfp32_hi, bv_hi);
	        //
    
    
		    //s += x[csr->j[k+0]] * csr->A[k+0];
		    //s += x[csr->j[k+1]] * csr->A[k+1];
		    //s += x[csr->j[k+2]] * csr->A[k+2];
		    //s += x[csr->j[k+3]] * csr->A[k+3];
		    //s += x[csr->j[k+4]] * csr->A[k+4];
		    //s += x[csr->j[k+5]] * csr->A[k+5];
		    //s += x[csr->j[k+6]] * csr->A[k+6];
		    //s += x[csr->j[k+7]] * csr->A[k+7];
            }
    
            s = svaddv(true_vec, sum);
            for (k = csr->i[row]; k < csr->i[row + 1]; k++) {
                 s += x[csr->j[k]] * csr->A[k];
            }
	} else {
	  //s = 0.0;
          for (k = csr->i[row]; k < csr->i[row + 1]; k++) {
              s += x[csr->j[k]] * csr->A[k];
          }
	}

        y[row] = s;
    }

}

#elif AVX2

#include <immintrin.h>

#define CSR_AVX2 4

void mult_csr(struct csr *csr, double *x, double *y)
{
    int l;
    for (int k = 0; k < csr->rows; k++) {
        int *j = csr->j + csr->i[k];
        double *A = csr->A + csr->i[k];
        __m256d s = _mm256_setzero_pd();
        for (l = csr->i[k]; l < csr->i[k + 1] - (CSR_AVX2 - 1); l += CSR_AVX2) {
            __m128i vj = _mm_stream_load_si128((__m128i *)j);
            __m256d vx = _mm256_i32gather_pd(x, vj, 8);
            __m256d va = (__m256d)_mm256_stream_load_si256((__m256i *)A);
            s = _mm256_fmadd_pd(vx, va, s);
            A += CSR_AVX2;
            j += CSR_AVX2;
        }

        //y[k] = s[0] + s[1] + s[2] + s[3];
        __m128d a = _mm256_castpd256_pd128(s);
        __m128d b = _mm256_extractf128_pd(s, 1);
        __m128d c = _mm_add_pd(a, b);
        __m128d d = _mm_add_sd(c, _mm_unpackhi_pd(c, c));
        y[k] = _mm_cvtsd_f64(d);

        for (; l < csr->i[k + 1]; l++) y[k] += x[*j++] * *A++;

    }
}

#endif


struct csr *create_csr_pad(int rows, int columns, int nnz, struct mtx *mtx)
{
    return create_csr(rows, columns, nnz, _BLOCK, mtx);
}

struct csr *create_csr(int rows, int columns, int nnz, int alignment, struct mtx *mtx)
{
    struct csr *csr = SPMV_ALLOC(struct csr, 1);
    csr->rows = rows;
    csr->columns = columns;
    csr->nnz = nnz;

    sort_mtx(nnz, mtx, by_row_mtx);

    int p = 0;
    for (int l = 0, k = 0; k < rows; k++) {
        while (l < nnz && mtx[l].i == k) { p++; l++; }
        int e = p % alignment;
        if (e != 0) p += alignment - e;
    }

    csr->i = SPMV_ALLOC(int, rows + 1);
    csr->j = SPMV_ALLOC(int, p);
    //csr->A = SPMV_ALLOC(double, p);
    csr->A = SPMV_ALLOC(bfloat16_t, p);

    csr->memusage = sizeof(int) * (rows + 1) + (sizeof(int) + sizeof(double)) * p;

    csr->i[0] = 0;
    for (int p = 0, l = 0, k = 0; k < rows; k++) {
        while (l < nnz && mtx[l].i == k) {
            csr->j[p] = mtx[l].j;
            csr->A[p] = mtx[l].a;
            p++; l++;
        }
        if (alignment != 1) {
            int e = p % alignment;
            if (e != 0) {
                for (int i = 0; i < alignment - e; i++) {
                    csr->j[p] = 0;
                    csr->A[p] = 0;
                    p++;
                }
            }
        }
        csr->i[k + 1] = p;
    }


    return csr;
}

void free_csr(struct csr *csr) {
    SPMV_FREE(csr->i);
    SPMV_FREE(csr->j);
    SPMV_FREE(csr->A);
    SPMV_FREE(csr);
}

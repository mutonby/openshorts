// CUDA kernels for osrender. Planes are NV12: luma (1 byte per pixel) and
// interleaved chroma (U,V per pixel at half resolution). Regenerate the PTX
// with:  nvcc -ptx -O3 -arch=compute_75 src/kernels.cu -o src/kernels.ptx

// swscale's default bicubic (B = 0, C = 0.6).
__device__ __forceinline__ float cubic(float x) {
    x = fabsf(x);
    if (x < 1.f) return (8.4f * x * x * x - 14.4f * x * x + 6.f) * (1.f / 6.f);
    if (x < 2.f) return (-3.6f * x * x * x + 18.f * x * x - 28.8f * x + 14.4f) * (1.f / 6.f);
    return 0.f;
}

// Scale the source rectangle (sx, sy, sw_, sh_ in this plane's pixels) into
// the destination rectangle (ox, oy, ow, oh) with a bicubic filter whose
// support widens with the reduction, like swscale, so shrinking does not alias.
// Fast path for upscale / 1:1 (fx == 1, fy == 1): precomputes 4x4 weights once
// and computes both U and V together when step == 2.
extern "C" __global__ void resample(const unsigned char* __restrict__ src, int sp, int sw, int sh,
                                    unsigned char* __restrict__ dst, int dp, int dw, int dh,
                                    float sx, float sy, float sw_, float sh_,
                                    int ox, int oy, int ow, int oh, int step) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= ow || y >= oh) return;
    int tx = ox + x, ty = oy + y;
    if (tx < 0 || ty < 0 || tx >= dw || ty >= dh) return;

    float kx = sw_ / ow, ky = sh_ / oh;
    float fx = fmaxf(kx, 1.f), fy = fmaxf(ky, 1.f);
    float cx = sx + (x + 0.5f) * kx - 0.5f;
    float cy = sy + (y + 0.5f) * ky - 0.5f;

    // Fast 4x4 path: covers TRACK, SPLIT, and all upscaled foreground layers.
    if (fx == 1.f && fy == 1.f) {
        int ix = (int)floorf(cx);
        int iy = (int)floorf(cy);
        float dx = cx - (float)ix;
        float dy = cy - (float)iy;
        float wx0 = cubic(1.f + dx), wx1 = cubic(dx), wx2 = cubic(1.f - dx), wx3 = cubic(2.f - dx);
        float wy0 = cubic(1.f + dy), wy1 = cubic(dy), wy2 = cubic(1.f - dy), wy3 = cubic(2.f - dy);
        float inv_wx = 1.f / (wx0 + wx1 + wx2 + wx3);
        float inv_wy = 1.f / (wy0 + wy1 + wy2 + wy3);
        wx0 *= inv_wx; wx1 *= inv_wx; wx2 *= inv_wx; wx3 *= inv_wx;
        wy0 *= inv_wy; wy1 *= inv_wy; wy2 *= inv_wy; wy3 *= inv_wy;

        int x0 = min(max(ix - 1, 0), sw - 1);
        int x1 = min(max(ix,     0), sw - 1);
        int x2 = min(max(ix + 1, 0), sw - 1);
        int x3 = min(max(ix + 2, 0), sw - 1);

        int ys[4] = {
            min(max(iy - 1, 0), sh - 1),
            min(max(iy,     0), sh - 1),
            min(max(iy + 1, 0), sh - 1),
            min(max(iy + 2, 0), sh - 1),
        };
        float wys[4] = { wy0, wy1, wy2, wy3 };

        if (step == 1) {
            float acc = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const unsigned char* row = src + ys[j] * sp;
                float r = wx0 * row[x0] + wx1 * row[x1] + wx2 * row[x2] + wx3 * row[x3];
                acc += wys[j] * r;
            }
            dst[ty * dp + tx] = (unsigned char)fminf(fmaxf(acc + 0.5f, 0.f), 255.f);
        } else {
            float acc0 = 0.f, acc1 = 0.f;
            int x02 = x0 * 2, x12 = x1 * 2, x22 = x2 * 2, x32 = x3 * 2;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const unsigned char* row = src + ys[j] * sp;
                float r0 = wx0 * row[x02]     + wx1 * row[x12]     + wx2 * row[x22]     + wx3 * row[x32];
                float r1 = wx0 * row[x02 + 1] + wx1 * row[x12 + 1] + wx2 * row[x22 + 1] + wx3 * row[x32 + 1];
                acc0 += wys[j] * r0;
                acc1 += wys[j] * r1;
            }
            unsigned char* d = dst + ty * dp + tx * 2;
            d[0] = (unsigned char)fminf(fmaxf(acc0 + 0.5f, 0.f), 255.f);
            d[1] = (unsigned char)fminf(fmaxf(acc1 + 0.5f, 0.f), 255.f);
        }
        return;
    }

    // General downscale path: precompute X weights in local array (<= 32 taps covers up to 8x shrink),
    // and compute both chroma channels in one pass when step == 2.
    float inv_fx = 1.f / fx, inv_fy = 1.f / fy;
    int x0 = (int)floorf(cx - 2.f * fx) + 1, x1 = (int)floorf(cx + 2.f * fx);
    int y0 = (int)floorf(cy - 2.f * fy) + 1, y1 = (int)floorf(cy + 2.f * fy);
    int nx = x1 - x0 + 1;

    if (nx <= 32) {
        float wx[32];
        int xs[32];
        float wx_sum = 0.f;
        for (int k = 0; k < nx; k++) {
            int i = x0 + k;
            float w = cubic((i - cx) * inv_fx);
            wx[k] = w;
            wx_sum += w;
            xs[k] = min(max(i, 0), sw - 1);
        }
        float inv_wxs = wx_sum != 0.f ? 1.f / wx_sum : 0.f;
        if (step == 1) {
            float acc = 0.f, wysum = 0.f;
            for (int j = y0; j <= y1; j++) {
                float wy = cubic((j - cy) * inv_fy);
                if (wy == 0.f) continue;
                const unsigned char* row = src + min(max(j, 0), sh - 1) * sp;
                float r = 0.f;
                for (int k = 0; k < nx; k++) r += wx[k] * row[xs[k]];
                acc += wy * r;
                wysum += wy;
            }
            float v = wysum != 0.f ? (acc * inv_wxs) / wysum : 0.f;
            dst[ty * dp + tx] = (unsigned char)fminf(fmaxf(v + 0.5f, 0.f), 255.f);
        } else {
            float acc0 = 0.f, acc1 = 0.f, wysum = 0.f;
            for (int j = y0; j <= y1; j++) {
                float wy = cubic((j - cy) * inv_fy);
                if (wy == 0.f) continue;
                const unsigned char* row = src + min(max(j, 0), sh - 1) * sp;
                float r0 = 0.f, r1 = 0.f;
                for (int k = 0; k < nx; k++) {
                    int idx = xs[k] * 2;
                    float w = wx[k];
                    r0 += w * row[idx];
                    r1 += w * row[idx + 1];
                }
                acc0 += wy * r0;
                acc1 += wy * r1;
                wysum += wy;
            }
            float norm = wysum != 0.f ? inv_wxs / wysum : 0.f;
            unsigned char* d = dst + ty * dp + tx * 2;
            d[0] = (unsigned char)fminf(fmaxf(acc0 * norm + 0.5f, 0.f), 255.f);
            d[1] = (unsigned char)fminf(fmaxf(acc1 * norm + 0.5f, 0.f), 255.f);
        }
        return;
    }

    // Extreme shrink (>8x) fallback: still shares weights across step==2.
    if (step == 1) {
        float acc = 0.f, wsum = 0.f;
        for (int j = y0; j <= y1; j++) {
            float wy = cubic((j - cy) * inv_fy);
            if (wy == 0.f) continue;
            const unsigned char* row = src + min(max(j, 0), sh - 1) * sp;
            for (int i = x0; i <= x1; i++) {
                float w = wy * cubic((i - cx) * inv_fx);
                acc += w * row[min(max(i, 0), sw - 1)];
                wsum += w;
            }
        }
        float v = wsum != 0.f ? acc / wsum : 0.f;
        dst[ty * dp + tx] = (unsigned char)fminf(fmaxf(v + 0.5f, 0.f), 255.f);
    } else {
        float acc0 = 0.f, acc1 = 0.f, wsum = 0.f;
        for (int j = y0; j <= y1; j++) {
            float wy = cubic((j - cy) * inv_fy);
            if (wy == 0.f) continue;
            const unsigned char* row = src + min(max(j, 0), sh - 1) * sp;
            for (int i = x0; i <= x1; i++) {
                float w = wy * cubic((i - cx) * inv_fx);
                int idx = min(max(i, 0), sw - 1) * 2;
                acc0 += w * row[idx];
                acc1 += w * row[idx + 1];
                wsum += w;
            }
        }
        float inv = wsum != 0.f ? 1.f / wsum : 0.f;
        unsigned char* d = dst + ty * dp + tx * 2;
        d[0] = (unsigned char)fminf(fmaxf(acc0 * inv + 0.5f, 0.f), 255.f);
        d[1] = (unsigned char)fminf(fmaxf(acc1 * inv + 0.5f, 0.f), 255.f);
    }
}

// One direction of a separable Gaussian blur over a whole plane.
// Precomputes normalized Gaussian weights in shared memory once per block.
extern "C" __global__ void blur(const unsigned char* __restrict__ src,
                                unsigned char* __restrict__ dst, int pitch,
                                int w, int h, int step, float sigma, int horizontal) {
    __shared__ float weights[129];
    int r = (int)ceilf(3.f * sigma);
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    float k = -0.5f / (sigma * sigma);

    if (r <= 64) {
        int taps = 2 * r + 1;
        if (tid < taps) {
            int d = tid - r;
            weights[tid] = __expf((float)(d * d) * k);
        }
        __syncthreads();
        // Normalize in thread 0 (taps <= 129 -> ~100ns once per block).
        if (tid == 0) {
            float sum = 0.f;
            for (int i = 0; i < taps; i++) sum += weights[i];
            float inv = sum > 0.f ? 1.f / sum : 0.f;
            for (int i = 0; i < taps; i++) weights[i] *= inv;
        }
        __syncthreads();
    }

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    if (r <= 64) {
        if (step == 1) {
            float acc = 0.f;
            if (horizontal) {
                const unsigned char* row = src + y * pitch;
                for (int i = -r; i <= r; i++) {
                    acc += weights[i + r] * row[min(max(x + i, 0), w - 1)];
                }
            } else {
                for (int i = -r; i <= r; i++) {
                    acc += weights[i + r] * src[min(max(y + i, 0), h - 1) * pitch + x];
                }
            }
            dst[y * pitch + x] = (unsigned char)(acc + 0.5f);
        } else {
            float acc0 = 0.f, acc1 = 0.f;
            if (horizontal) {
                const unsigned char* row = src + y * pitch;
                for (int i = -r; i <= r; i++) {
                    int idx = min(max(x + i, 0), w - 1) * 2;
                    float wt = weights[i + r];
                    acc0 += wt * row[idx];
                    acc1 += wt * row[idx + 1];
                }
            } else {
                int x2 = x * 2;
                for (int i = -r; i <= r; i++) {
                    const unsigned char* p = src + min(max(y + i, 0), h - 1) * pitch + x2;
                    float wt = weights[i + r];
                    acc0 += wt * p[0];
                    acc1 += wt * p[1];
                }
            }
            unsigned char* d = dst + y * pitch + x * 2;
            d[0] = (unsigned char)(acc0 + 0.5f);
            d[1] = (unsigned char)(acc1 + 0.5f);
        }
        return;
    }

    for (int c = 0; c < step; c++) {
        float acc = 0.f, wsum = 0.f;
        for (int i = -r; i <= r; i++) {
            int xx = horizontal ? min(max(x + i, 0), w - 1) : x;
            int yy = horizontal ? y : min(max(y + i, 0), h - 1);
            float wt = __expf((float)(i * i) * k);
            acc += wt * src[yy * pitch + xx * step + c];
            wsum += wt;
        }
        dst[y * pitch + x * step + c] = (unsigned char)(acc / wsum + 0.5f);
    }
}

// Alpha-blend a pre-converted overlay plane (values + alpha, tightly packed
// at the plane's size) onto a plane of the frame.
extern "C" __global__ void blend(unsigned char* __restrict__ dst, int dp, int w, int h, int step,
                                 const unsigned char* __restrict__ ov,
                                 const unsigned char* __restrict__ oa) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    unsigned char a8 = oa[y * w + x];
    if (a8 == 0) return;
    float a = a8 * (1.f / 255.f);
    float inv_a = 1.f - a;
    if (step == 1) {
        float v = dst[y * dp + x];
        dst[y * dp + x] = (unsigned char)(v * inv_a + ov[y * w + x] * a + 0.5f);
    } else {
        unsigned char* d = dst + y * dp + x * 2;
        const unsigned char* o = ov + (y * w + x) * 2;
        d[0] = (unsigned char)(d[0] * inv_a + o[0] * a + 0.5f);
        d[1] = (unsigned char)(d[1] * inv_a + o[1] * a + 0.5f);
    }
}

// Downscale an NV12 CUDA frame directly to tightly packed RGB24 (bgr=0) or BGR24 (bgr=1)
// for GPU-side scene detection (48x27) and face/person analysis (640x360), eliminating
// full-resolution host downloads and CPU swscale.
extern "C" __global__ void nv12_to_rgb_small(
    const unsigned char* __restrict__ sy, const unsigned char* __restrict__ suv,
    int sp, int sw, int sh,
    unsigned char* __restrict__ dst, int dw, int dh,
    int bgr, int bt709) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;

    float sx0 = (float)x * (float)sw / (float)dw;
    float sx1 = (float)(x + 1) * (float)sw / (float)dw;
    float sy0 = (float)y * (float)sh / (float)dh;
    float sy1 = (float)(y + 1) * (float)sh / (float)dh;

    // Area-average up to a 4x4 grid inside the destination pixel's source footprint
    // so even heavy reductions (1920x1080 -> 48x27) are crisp and alias-free.
    int nx = min(max((int)ceilf(sx1 - sx0), 1), 4);
    int ny = min(max((int)ceilf(sy1 - sy0), 1), 4);
    float y_acc = 0.f, u_acc = 0.f, v_acc = 0.f;
    float step_x = (sx1 - sx0) / (float)nx;
    float step_y = (sy1 - sy0) / (float)ny;
    int swc = sw >> 1, shc = sh >> 1;

    for (int j = 0; j < ny; j++) {
        int py = min(max((int)(sy0 + (j + 0.5f) * step_y), 0), sh - 1);
        int cy = min(py >> 1, shc - 1);
        const unsigned char* yrow = sy + py * sp;
        const unsigned char* uvrow = suv + cy * sp;
        for (int i = 0; i < nx; i++) {
            int px = min(max((int)(sx0 + (i + 0.5f) * step_x), 0), sw - 1);
            int cx = min(px >> 1, swc - 1);
            y_acc += (float)yrow[px];
            u_acc += (float)uvrow[cx * 2];
            v_acc += (float)uvrow[cx * 2 + 1];
        }
    }
    float inv_n = 1.f / (float)(nx * ny);
    float Y = (y_acc * inv_n - 16.f) * (255.f / 219.f);
    float U = (u_acc * inv_n - 128.f) * (255.f / 224.f);
    float V = (v_acc * inv_n - 128.f) * (255.f / 224.f);

    float R, G, B;
    if (bt709) {
        R = Y + 1.5748f * V;
        G = Y - 0.187324f * U - 0.468124f * V;
        B = Y + 1.8556f * U;
    } else {
        R = Y + 1.402f * V;
        G = Y - 0.344136f * U - 0.714136f * V;
        B = Y + 1.772f * U;
    }
    unsigned char r8 = (unsigned char)fminf(fmaxf(R + 0.5f, 0.f), 255.f);
    unsigned char g8 = (unsigned char)fminf(fmaxf(G + 0.5f, 0.f), 255.f);
    unsigned char b8 = (unsigned char)fminf(fmaxf(B + 0.5f, 0.f), 255.f);

    unsigned char* out = dst + (y * dw + x) * 3;
    if (bgr) {
        out[0] = b8; out[1] = g8; out[2] = r8;
    } else {
        out[0] = r8; out[1] = g8; out[2] = b8;
    }
}

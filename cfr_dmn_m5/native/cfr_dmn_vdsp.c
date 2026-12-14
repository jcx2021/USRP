#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { LOG2_N = 10, WINDOW = 1 << LOG2_N, HOP = WINDOW / 2,
       BINS = 512, CELLS = BINS * BINS, WORKERS = 4 };

typedef struct {
    FFTSetup fft[WORKERS];
    float hamming[WINDOW];
    float scale;
    float real[CELLS];
    float imag[CELLS];
    float magnitude[CELLS];
} Frontend;

typedef struct {
    Frontend *front;
    const float *iq;
    size_t samples;
    size_t width;
    size_t large;
} Work;

void cfr_vdsp_destroy(Frontend *front) {
    if (front == NULL) return;
    for (size_t w = 0; w < WORKERS; ++w) {
        if (front->fft[w] != NULL) vDSP_destroy_fftsetup(front->fft[w]);
    }
    free(front);
}

Frontend *cfr_vdsp_create(const float *window, float scale) {
    Frontend *front = calloc(1, sizeof(*front));
    if (front == NULL) return NULL;
    memcpy(front->hamming, window, sizeof(front->hamming));
    front->scale = scale;
    for (size_t w = 0; w < WORKERS; ++w) {
        front->fft[w] = vDSP_create_fftsetup(LOG2_N, kFFTRadix2);
        if (front->fft[w] == NULL) {
            cfr_vdsp_destroy(front);
            return NULL;
        }
    }
    return front;
}

static void transform(const Work *work, FFTSetup setup, size_t frame, DSPSplitComplex fft) {
    const size_t center = frame * HOP;
    const size_t begin = center >= HOP ? center - HOP : 0;
    const size_t end = center + HOP < work->samples ? center + HOP : work->samples;
    const size_t offset = center >= HOP ? 0 : HOP - center;
    const size_t size = end - begin;

    // The first and last windows extend beyond the capture and have zero padding.
    if (size != WINDOW) {
        memset(fft.realp, 0, WINDOW * sizeof(float));
        memset(fft.imagp, 0, WINDOW * sizeof(float));
    }
    DSPSplitComplex target = {fft.realp + offset, fft.imagp + offset};
    vDSP_ctoz((const DSPComplex *)(work->iq + 2 * begin), 2, &target, 1, size);
    vDSP_vmul(fft.realp, 1, work->front->hamming, 1, fft.realp, 1, WINDOW);
    vDSP_vmul(fft.imagp, 1, work->front->hamming, 1, fft.imagp, 1, WINDOW);
    vDSP_fft_zip(setup, &fft, 1, LOG2_N, kFFTDirection_Forward);
    vDSP_vsmul(fft.realp, 1, &work->front->scale, fft.realp, 1, WINDOW);
    vDSP_vsmul(fft.imagp, 1, &work->front->scale, fft.imagp, 1, WINDOW);
}

static void transform_tile(void *opaque, size_t worker) {
    const Work *work = opaque;
    FFTSetup setup = work->front->fft[worker];
    const size_t first = (BINS / WORKERS) * worker;
    const size_t last = first + BINS / WORKERS;
    size_t frame = first * work->width + (first < work->large ? first : work->large);
    _Alignas(64) float re[2][WINDOW], im[2][WINDOW], pr[WINDOW], pi[WINDOW];
    DSPSplitComplex prev = {re[0], im[0]}, curr = {re[1], im[1]}, product = {pr, pi};
    transform(work, setup, frame, prev);

    for (size_t t = first; t < last; ++t) {
        float *real = work->front->real + t * BINS;
        float *imag = work->front->imag + t * BINS;
        const size_t width = work->width + (t < work->large);
        memset(real, 0, BINS * sizeof(float));
        memset(imag, 0, BINS * sizeof(float));

        for (size_t step = 0; step < width; ++step) {
            transform(work, setup, ++frame, curr);
            vDSP_zvmul(&prev, 1, &curr, 1, &product, 1, WINDOW, -1);
            for (size_t bin = 0; bin < BINS; ++bin) {
                real[bin] += pr[2 * bin] - pr[2 * bin + 1];
                imag[bin] += pi[2 * bin] - pi[2 * bin + 1];
            }
            DSPSplitComplex swap = prev;
            prev = curr;
            curr = swap;
        }
        const float reciprocal = 1.0f / (float)width;
        vDSP_vsmul(real, 1, &reciprocal, real, 1, BINS);
        vDSP_vsmul(imag, 1, &reciprocal, imag, 1, BINS);
    }
}

static void normalize_plane(float *plane) {
    for (size_t i = 0; i < CELLS; ++i) {
        if (!isfinite(plane[i])) plane[i] = 0.0f;
    }
    float mean, std;
    vDSP_meanv(plane, 1, &mean, CELLS);
    mean = -mean;
    vDSP_vsadd(plane, 1, &mean, plane, 1, CELLS);
    vDSP_rmsqv(plane, 1, &std, CELLS);
    const float gain = std < 1e-6f ? 1.0f : 1.0f / std;
    vDSP_vsmul(plane, 1, &gain, plane, 1, CELLS);
}

int cfr_vdsp_field(Frontend *front, const float *iq, size_t samples, float *output) {
    if (front == NULL || iq == NULL || output == NULL || samples > (SIZE_MAX - WINDOW) / 2) {
        return -1;
    }
    size_t pairs = (samples + HOP - 1) / HOP;
    if (pairs < BINS) return -1;
    Work work = {front, iq, samples, pairs / BINS, pairs % BINS};
    dispatch_apply_f(WORKERS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     &work, transform_tile);

    DSPSplitComplex field = {front->real, front->imag};
    float *magnitude = front->magnitude;
    float peak;
    vDSP_zvabs(&field, 1, magnitude, 1, CELLS);
    vDSP_maxv(magnitude, 1, &peak, CELLS);
    if (peak == 0.0f) {
        memset(output, 0, CELLS * 2 * sizeof(float));
        return 0;
    }
    const float offset = 1e-12f * peak;
    vDSP_vsadd(magnitude, 1, &offset, magnitude, 1, CELLS);
    const int n = CELLS;
    vvsqrtf(magnitude, magnitude, &n);
    vDSP_vdiv(magnitude, 1, field.realp, 1, field.realp, 1, CELLS);
    vDSP_vdiv(magnitude, 1, field.imagp, 1, field.imagp, 1, CELLS);
    normalize_plane(field.realp);
    normalize_plane(field.imagp);
    vDSP_zvabs(&field, 1, magnitude, 1, CELLS);
    float mean;
    vDSP_meanv(magnitude, 1, &mean, CELLS);
    const float gain = 1.0f / (mean + 1e-6f);

    // Transpose time-major accumulators, shift the frequency axis and interleave I/Q.
    for (size_t start = 0; start < BINS; start += 16) {
        for (size_t t = 0; t < BINS; ++t) {
            for (size_t f = start; f < start + 16; ++f) {
                size_t in = t * BINS + f;
                size_t out = 2 * (((f + BINS / 2) % BINS) * BINS + t);
                output[out] = field.realp[in] * gain;
                output[out + 1] = field.imagp[in] * gain;
            }
        }
    }
    return 0;
}

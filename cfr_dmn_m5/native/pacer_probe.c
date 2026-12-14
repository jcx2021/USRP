/* Darwin-only pacing diagnostic. All sample timestamps share the Mach clock. */

#define _DARWIN_C_SOURCE 1

#include <errno.h>
#include <mach/kern_return.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <sys/event.h>

struct cfr_pacer_sample {
    uint64_t entered_tick;
    uint64_t sleep_until_tick;
    uint64_t woke_tick;
    uint64_t finished_tick;
    int32_t wait_status;
    uint32_t did_wait;
};

uint64_t cfr_pacer_now(void) {
    return mach_absolute_time();
}

int32_t cfr_pacer_timebase(uint32_t *numer, uint32_t *denom) {
    if (!numer || !denom) return KERN_INVALID_ARGUMENT;
    mach_timebase_info_data_t base;
    const kern_return_t status = mach_timebase_info(&base);
    if (status == KERN_SUCCESS) {
        *numer = base.numer;
        *denom = base.denom;
    }
    return status;
}

static struct cfr_pacer_sample begin_sample(uint64_t target_tick, uint64_t lead_ticks) {
    const uint64_t entered = mach_absolute_time();
    const uint64_t deadline = lead_ticks < target_tick ? target_tick - lead_ticks : 0;
    return (struct cfr_pacer_sample){
        .entered_tick = entered,
        .sleep_until_tick = deadline,
        .woke_tick = entered,
        .did_wait = deadline > entered,
    };
}

static int32_t finish_sample(struct cfr_pacer_sample sample, uint64_t target_tick,
                             uint32_t spin_to_target, struct cfr_pacer_sample *out) {
    sample.finished_tick = sample.woke_tick;
    if (spin_to_target && sample.wait_status == 0) {
        while (sample.finished_tick < target_tick) sample.finished_tick = mach_absolute_time();
    }
    *out = sample;
    return sample.wait_status;
}

int32_t cfr_pacer_wait(uint64_t target_tick, uint64_t lead_ticks,
                       uint32_t spin_to_target, struct cfr_pacer_sample *out) {
    if (!out || spin_to_target > 1) return KERN_INVALID_ARGUMENT;
    struct cfr_pacer_sample sample = begin_sample(target_tick, lead_ticks);
    if (sample.did_wait) {
        sample.wait_status = mach_wait_until(sample.sleep_until_tick);
        sample.woke_tick = mach_absolute_time();
    }
    return finish_sample(sample, target_tick, spin_to_target, out);
}

/* Use one dedicated queue per pilot thread. The caller closes the descriptor. */
int32_t cfr_pacer_open_kqueue(void) {
    return kqueue();
}

int32_t cfr_pacer_wait_kqueue(int32_t fd, uint64_t target_tick, uint64_t lead_ticks,
                             uint32_t spin_to_target, struct cfr_pacer_sample *out) {
    if (!out || spin_to_target > 1 || fd < 0) return EINVAL;

    struct cfr_pacer_sample sample = begin_sample(target_tick, lead_ticks);
    if (sample.sleep_until_tick > INT64_MAX) return EINVAL;
    if (sample.did_wait) {
        const struct kevent64_s request = {
            .ident = 1,
            .filter = EVFILT_TIMER,
            .flags = EV_ADD | EV_ONESHOT,
            .fflags = NOTE_ABSOLUTE | NOTE_MACHTIME | NOTE_CRITICAL,
            .data = (int64_t)sample.sleep_until_tick,
        };
        struct kevent64_s event;
        const int count = kevent64(fd, &request, 1, &event, 1, 0, 0);
        sample.woke_tick = mach_absolute_time();
        if (count < 0) {
            sample.wait_status = errno;
        } else if (count != 1 || event.ident != request.ident || event.filter != EVFILT_TIMER) {
            sample.wait_status = EIO;
        } else if (event.flags & EV_ERROR) {
            sample.wait_status = event.data ? (int32_t)event.data : EIO;
        }
    }
    return finish_sample(sample, target_tick, spin_to_target, out);
}

/* Requested class of the calling thread. UINT32_MAX indicates a getter error. */
uint32_t cfr_pacer_qos(void) {
    qos_class_t qos;
    if (pthread_get_qos_class_np(pthread_self(), &qos, 0) != 0) return UINT32_MAX;
    return (uint32_t)qos;
}

int32_t cfr_pacer_set_user_initiated(void) {
    return pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
}

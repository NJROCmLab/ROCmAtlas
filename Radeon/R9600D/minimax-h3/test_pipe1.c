/* SPDX-License-Identifier: MIT */
/*
 * User-mode test built with the target DKMS flags and headers. The included
 * functions come verbatim from the patched tree. Only the hardware boundary,
 * kernel logging and locks are simulated. No device or register is accessed.
 */
#include "amdgpu.h"
#include "amdgpu_mes.h"
#include "mes_v12_api_def.h"

extern int printf(const char *, ...);
extern void exit(int) __attribute__((noreturn));

static_assert(AMDGPU_MES_KIQ_PIPE == 1);
static_assert(AMDGPU_MES_SCHED_PIPE == 0);
static_assert(MES_SCH_API_INV_TLBS == 20);

enum route {
	PASID_GFX, PASID_MM, OTHER_PIPE, OTHER_OPCODE,
	OTHER_DEVICE, OTHER_SUBSYSTEM, OTHER_VENDOR, OTHER_SUBVENDOR
};

struct scenario {
	const char *name;
	enum route route;
	u64 initial;
	unsigned int change_on_poll; /* Zero means the model never writes again. */
	u64 next;
	long query_result;
	int expected_return;
	unsigned int expected_polls;
};

static const struct scenario *scenario;
static struct amdgpu_device gpu;
static struct pci_dev pci;
static union {
	u64 aligned[2];
	u32 words[4];
} wb;

enum { slot = 2, pasid = 5494, start_seq = 30 };
static const u64 wb_base = 0x10000, fence_base = 0x20000;
static struct amdgpu_ring *expected_ring;
static unsigned int expected_opcode, expected_hub;
static unsigned int waits, writes, polls, traces, errors, releases;
static bool slot_owned, ring_locked, committed;

static void check(bool ok, const char *expression, int line)
{
	if (!ok) {
		printf("FAIL %s, line %d: %s\n", scenario->name, line, expression);
		exit(1);
	}
}
#define CHECK(x) check(!!(x), #x, __LINE__)

static int model_wb_get(struct amdgpu_device *adev, u32 *offset)
{
	CHECK(adev == &gpu && !slot_owned);
	slot_owned = true;
	*offset = slot;
	return 0;
}

static void model_wb_free(struct amdgpu_device *adev, u32 offset)
{
	CHECK(adev == &gpu && offset == slot && slot_owned && !ring_locked);
	CHECK(polls == scenario->expected_polls);
	CHECK(traces == (scenario->expected_polls != 0));
	slot_owned = false;
	releases++;
}

static void model_write(struct amdgpu_ring *ring, const void *packet, unsigned int ndw)
{
	const union MESAPI__INV_TLBS *inv = packet;
	const union MESAPI__QUERY_MES_STATUS *query = packet;
	const union MESAPI__MISC *misc = packet;
	const struct MES_API_STATUS *api;

	CHECK(ring == expected_ring && slot_owned && ring_locked);
	CHECK(waits == 1 && writes < 2 && !committed);
	CHECK(ndw == API_FRAME_SIZE_IN_DWORDS);
	if (writes == 0) {
		CHECK(inv->header.opcode == expected_opcode);
		if (expected_opcode == MES_SCH_API_INV_TLBS) {
			CHECK(inv->invalidate_tlbs.inv_sel_id == pasid);
			CHECK(inv->invalidate_tlbs.hub_id == expected_hub);
			api = &inv->api_status;
		} else {
			api = &misc->api_status;
		}
		CHECK(api->api_completion_fence_addr == wb_base + slot * sizeof(u32));
		CHECK(api->api_completion_fence_value == 1);
		CHECK(READ_ONCE(wb.aligned[1]) == 0);
	} else {
		CHECK(query->header.opcode == MES_SCH_API_QUERY_SCHEDULER_STATUS);
		CHECK(query->api_status.api_completion_fence_addr == fence_base);
		CHECK(query->api_status.api_completion_fence_value == start_seq + 1);
	}
	writes++;
}

static void model_commit(struct amdgpu_ring *ring)
{
	CHECK(ring == expected_ring && writes == 2 && ring_locked);
	committed = true;
}

static long model_wait(struct amdgpu_ring *ring, u32 seq, long timeout)
{
	CHECK(ring == expected_ring && slot_owned && timeout > 0);
	if (++waits == 1) {
		CHECK(ring_locked && !committed);
		CHECK(seq == start_seq + 1 - ring->fence_drv.num_fences_mask);
		return timeout;
	}
	CHECK(waits == 2 && !ring_locked && committed && seq == start_seq + 1);
	WRITE_ONCE(wb.aligned[1], scenario->initial);
	return scenario->query_result;
}

static void model_delay(unsigned int usec)
{
	CHECK(usec == 1 && slot_owned && !ring_locked && waits == 2);
	CHECK(++polls <= 50);
	if (polls == scenario->change_on_poll)
		WRITE_ONCE(wb.aligned[1], scenario->next);
}

static void model_trace(const char *fmt, int pipe, unsigned int seq, unsigned int offset,
			unsigned int id, unsigned int hub, long wait_ret,
			u64 first, u64 last, unsigned int samples)
{
	CHECK(!__builtin_strcmp(fmt, "MES INV_TLBS pre-recovery pipe=%d seq=%u wb=%u pasid=%u fw_hub=%u fence_wait_ret=%ld first=0x%016llx last=0x%016llx polls=%u\n"));
	CHECK(slot_owned && !ring_locked && committed && waits == 2 && !errors);
	CHECK(pipe == AMDGPU_MES_KIQ_PIPE && seq == start_seq + 1 && offset == slot);
	CHECK(id == pasid && hub == expected_hub && wait_ret == scenario->query_result);
	CHECK(first == 0 && last == READ_ONCE(wb.aligned[1]));
	CHECK(polls == samples && samples == scenario->expected_polls);
	printf("MODEL ");
	printf(fmt, pipe, seq, offset, id, hub, wait_ret, first, last, samples);
	traces++;
}

static void model_err(const char *fmt, ...)
{
	__builtin_va_list args;
	u64 status;

	CHECK(slot_owned && !ring_locked && waits == 2);
	CHECK(__builtin_strstr(fmt, "failed to respond to msg=%s"));
	__builtin_va_start(args, fmt);
	CHECK(__builtin_va_arg(args, int) == expected_ring - gpu.mes.ring);
	(void)__builtin_va_arg(args, const char *); /* opcode name */
	if (__builtin_strstr(fmt, "(%s)"))
		(void)__builtin_va_arg(args, const char *); /* sub-opcode name */
	CHECK(__builtin_va_arg(args, long) == scenario->query_result);
	status = (u64)__builtin_va_arg(args, unsigned int) << 32;
	status |= __builtin_va_arg(args, unsigned int);
	__builtin_va_end(args);
	CHECK(status == READ_ONCE(wb.aligned[1]));
	errors++;
}

/* Rebind device operations after including the genuine types and ABI. */
#undef dev_info
#undef dev_err
#undef dev_dbg
#undef udelay
#undef spin_lock_irqsave
#undef spin_unlock_irqrestore
#undef amdgpu_sriov_vf
#define dev_info(dev, ...) model_trace(__VA_ARGS__)
#define dev_err(dev, ...) model_err(__VA_ARGS__)
#define dev_dbg(dev, ...) do {} while (0)
#define udelay(usec) model_delay(usec)
#define spin_lock_irqsave(lock, flags) do { \
	(void)(lock); CHECK(!ring_locked); (flags) = 0; ring_locked = true; \
} while (0)
#define spin_unlock_irqrestore(lock, flags) do { \
	(void)(lock); (void)(flags); CHECK(ring_locked); ring_locked = false; \
} while (0)
#define amdgpu_sriov_vf(adev) false
#define amdgpu_emu_mode 0
#define halt_if_hws_hang 0
#define amdgpu_wb_get model_wb_get
#define amdgpu_wb_free model_wb_free
#define amdgpu_ring_alloc(ring, ndw) (0)
#define amdgpu_ring_write_multiple model_write
#define amdgpu_ring_commit model_commit
#define amdgpu_ring_undo(ring) CHECK(false)
#define amdgpu_fence_wait_polling model_wait

#include "mes_pipe1_test_slice.inc"

static int submit(enum route route)
{
	struct mes_inv_tlbs_pasid_input input = {
		.pasid = pasid, .flush_type = 2, .hub_id = AMDGPU_GFXHUB(0)
	};
	union MESAPI__MISC misc = {0};
	union MESAPI__INV_TLBS inv = {0};

	if (route == OTHER_PIPE) {
		inv.header.opcode = MES_SCH_API_INV_TLBS;
		inv.invalidate_tlbs.inv_sel_id = pasid;
		return mes_v12_0_submit_pkt_and_poll_completion(&gpu.mes, AMDGPU_MES_SCHED_PIPE,
			&inv, sizeof(inv), offsetof(union MESAPI__INV_TLBS, api_status));
	}
	if (route == OTHER_OPCODE) {
		misc.header.opcode = MES_SCH_API_MISC;
		return mes_v12_0_submit_pkt_and_poll_completion(&gpu.mes, AMDGPU_MES_KIQ_PIPE,
			&misc, sizeof(misc), offsetof(union MESAPI__MISC, api_status));
	}
	if (route == PASID_MM)
		input.hub_id = AMDGPU_MMHUB0(0);
	return mes_v12_0_inv_tlbs_pasid(&gpu.mes, &input);
}

static void exercise(const struct scenario *s)
{
	scenario = s;
	waits = writes = polls = traces = errors = releases = 0;
	slot_owned = ring_locked = committed = false;
	gpu.pdev = &pci;
	gpu.mes.adev = &gpu;
	gpu.wb.wb = wb.words;
	gpu.wb.gpu_addr = wb_base;
	WRITE_ONCE(wb.aligned[1], ~0ULL);
	pci.vendor = s->route == OTHER_VENDOR ? 0xffff : 0x1002;
	pci.device = s->route == OTHER_DEVICE ? 0xffff : 0x7551;
	pci.subsystem_vendor = s->route == OTHER_SUBVENDOR ? 0xffff : 0x1002;
	pci.subsystem_device = s->route == OTHER_SUBSYSTEM ? 0xffff : 0x0e11;
	expected_hub = s->route == PASID_MM ? 1 : 0;
	expected_opcode = s->route == OTHER_OPCODE ? MES_SCH_API_MISC : MES_SCH_API_INV_TLBS;
	expected_ring = &gpu.mes.ring[s->route == OTHER_PIPE ? AMDGPU_MES_SCHED_PIPE : AMDGPU_MES_KIQ_PIPE];
	expected_ring->fence_drv.sync_seq = start_seq;
	expected_ring->fence_drv.num_fences_mask = 15;
	expected_ring->fence_drv.gpu_addr = fence_base;

	CHECK(submit(s->route) == s->expected_return);
	CHECK(!slot_owned && releases == 1 && waits == 2 && writes == 2);
	CHECK(errors == (s->expected_return != 0));
	printf("PASS %s\n", s->name);
}

int main(void)
{
	const u64 fw_error = 0x8000140100000000ULL;
	const long done = 2099962;
	const struct scenario cases[] = {
		/* name, route, first, change-on-poll, next, query result, return, polls */
		{"immediate success", PASID_GFX, 1, 0, 0, done, 0, 0},
		{"first poll succeeds", PASID_GFX, 0, 1, 1, done, 0, 1},
		{"MM hub last poll succeeds", PASID_MM, 0, 50, 1, done, 0, 50},
		{"encoded error before poll", PASID_GFX, fw_error, 0, 0, done, -ETIMEDOUT, 0},
		{"late firmware error", PASID_GFX, 0, 3, fw_error, done, -ETIMEDOUT, 3},
		{"zero through deadline", PASID_GFX, 0, 0, 0, done, -ETIMEDOUT, 50},
		{"write outside observation window", PASID_GFX, 0, 51, 1, done, -ETIMEDOUT, 50},
		{"malformed immediate status", PASID_GFX, 2, 0, 0, done, -ETIMEDOUT, 0},
		{"malformed late status", PASID_MM, 0, 1, 0x100000001ULL, done, -ETIMEDOUT, 1},
		{"query fence timeout", PASID_GFX, 0, 1, 1, 0, -ETIMEDOUT, 0},
		{"query timeout with success word", PASID_GFX, 1, 0, 0, 0, -ETIMEDOUT, 0},
		{"scheduler pipe excluded", OTHER_PIPE, 0, 1, 1, done, -ETIMEDOUT, 0},
		{"other opcode excluded", OTHER_OPCODE, 0, 1, 1, done, -ETIMEDOUT, 0},
		{"other device excluded", OTHER_DEVICE, 0, 1, 1, done, -ETIMEDOUT, 0},
		{"other subsystem excluded", OTHER_SUBSYSTEM, 0, 1, 1, done, -ETIMEDOUT, 0},
		{"other vendor excluded", OTHER_VENDOR, 0, 1, 1, done, -ETIMEDOUT, 0},
		{"other subvendor excluded", OTHER_SUBVENDOR, 0, 1, 1, done, -ETIMEDOUT, 0},
		{"legacy low-word success preserved", OTHER_PIPE, 2, 0, 0, done, 0, 0},
	};
	unsigned int i;

	for (i = 0; i < ARRAY_SIZE(cases); i++)
		exercise(&cases[i]);
	return 0;
}

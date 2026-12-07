// Native C++20 + CPython C-API + ARMv8.2-FP16 NEON + Apple GCD extension for
// Qwen4-35B-A3B-abliterated-MLX on Apple Silicon (M2 Ultra).
//
// Why C++20 + CPython C-API + ARM64 NEON + GCD (with Metal Shading Language on GPU):
//   - Zero FFI / ctypes / NumPy marshaling overhead: direct CPython METH_FASTCALL
//     vectorcalls and PEP 3118 zero-copy PyObject_GetBuffer directly onto MLX unified
//     memory arrays (`format='e'` IEEE-754 _Float16).
//   - Direct Apple Silicon hardware APIs: <arm_neon.h> float16x8_t / float32x4_t,
//     <dispatch/dispatch.h> dispatch_apply on QOS_CLASS_USER_INTERACTIVE queues,
//     and <pthread/qos.h> pthread_set_qos_class_self_np (P-core QoS scheduling hint).
//   - Flat L1-resident C++ DecodeRunner eliminating ~589 Python calls, 132 getattr,
//     82 Module.__getattr__, and 197 Cache.__getitem__/__setitem__ calls per token.

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <structmember.h>

#include <arm_neon.h>
#include <compression.h>
#include <dispatch/dispatch.h>
#include <pthread/qos.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <new>
#include <vector>

namespace {

// Minimal RAII wrapper for owned PyObject* references (zero leak / exception safe).
struct PyRef {
    PyObject* p = nullptr;
    PyRef() = default;
    explicit PyRef(PyObject* ptr) : p(ptr) {}
    ~PyRef() { Py_XDECREF(p); }
    PyRef(const PyRef&) = delete;
    PyRef& operator=(const PyRef&) = delete;
    PyRef(PyRef&& o) noexcept : p(o.p) { o.p = nullptr; }
    PyRef& operator=(PyRef&& o) noexcept {
        if (this != &o) { Py_XDECREF(p); p = o.p; o.p = nullptr; }
        return *this;
    }
    void reset(PyObject* ptr = nullptr) { Py_XDECREF(p); p = ptr; }
    PyObject* release() { PyObject* t = p; p = nullptr; return t; }
    explicit operator bool() const { return p != nullptr; }
    static PyRef borrow(PyObject* ptr) { Py_XINCREF(ptr); return PyRef(ptr); }
};

// RAII PEP 3118 buffer guard: guarantees PyBuffer_Release even for 0-byte buffers (view.buf == nullptr)
// and across every return / exception path.
struct PyBufferGuard {
    Py_buffer view = {};
    bool active = false;
    PyBufferGuard() = default;
    ~PyBufferGuard() { release(); }
    PyBufferGuard(const PyBufferGuard&) = delete;
    PyBufferGuard& operator=(const PyBufferGuard&) = delete;
    int acquire(PyObject* obj, int flags) {
        release();
        int rc = PyObject_GetBuffer(obj, &view, flags);
        if (rc == 0) active = true;
        return rc;
    }
    void release() {
        if (active) {
            PyBuffer_Release(&view);
            active = false;
        }
    }
};

// Strict CPython scalar parsers: never leave an active exception uncaught before another C-API call.
static inline bool parse_bool_strict(PyObject* obj, bool& out) {
    int rv = PyObject_IsTrue(obj);
    if (rv < 0) return false;
    out = (rv != 0);
    return true;
}

static inline bool parse_double_strict(PyObject* obj, double& out) {
    double v = PyFloat_AsDouble(obj);
    if (v == -1.0 && PyErr_Occurred()) return false;
    out = v;
    return true;
}

static inline bool parse_long_strict(PyObject* obj, long& out) {
    long v = PyLong_AsLong(obj);
    if (v == -1 && PyErr_Occurred()) return false;
    out = v;
    return true;
}

static inline bool parse_int_strict(PyObject* obj, int& out) {
    long v = PyLong_AsLong(obj);
    if (v == -1 && PyErr_Occurred()) return false;
    out = static_cast<int>(v);
    return true;
}

static inline bool parse_u64_strict(PyObject* obj, uint64_t& out) {
    unsigned long long v = PyLong_AsUnsignedLongLong(obj);
    if (v == static_cast<unsigned long long>(-1) && PyErr_Occurred()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

static inline bool parse_ssize_strict(PyObject* obj, Py_ssize_t& out) {
    Py_ssize_t v = PyLong_AsSsize_t(obj);
    if (v == -1 && PyErr_Occurred()) return false;
    out = v;
    return true;
}

// Interned attribute name cache for zero-allocation PyObject_GetAttr / SetAttr.
struct Interns {
    PyObject* s_cache = nullptr;
    PyObject* s_caches = nullptr;
    PyObject* s_keys = nullptr;
    PyObject* s_values = nullptr;
    PyObject* s_offset = nullptr;
    PyObject* s_lengths = nullptr;
    PyObject* s_left_padding = nullptr;
    PyObject* s_bits = nullptr;
    PyObject* s_kv_tail = nullptr;
    PyObject* s_update_and_fetch = nullptr;
    PyObject* s_is_q8_kv = nullptr;
    PyObject* s_update_q8 = nullptr;
    PyObject* s_kw_idx_vals_tail = nullptr;
    PyObject* s_kw_base_blocks = nullptr;
    PyObject* s_kw_idx_stride = nullptr;
    PyObject* s_kw_keys_tail = nullptr;
    PyObject* s_kw_values_tail = nullptr;
    PyObject* s_kw_base_len = nullptr;
    PyObject* s_compact_idx = nullptr;
    PyObject* s_step_s1 = nullptr;
    PyObject* s_is_live_paged = nullptr;
    PyObject* s_arena = nullptr;
    PyObject* s_arena_k = nullptr;
    PyObject* s_arena_v = nullptr;
    PyObject* s_arena_idx = nullptr;
    PyObject* s_page_table = nullptr;
    PyObject* s_base_len = nullptr;
    PyObject* s_base_blocks = nullptr;
    PyObject* s_shape = nullptr;
    PyObject* s_dtype = nullptr;
    PyObject* s_astype = nullptr;
    PyObject* s_tolist = nullptr;
    PyObject* s__idx = nullptr;
    PyObject* s_right_padding = nullptr;
    PyObject* s_mb_tail = nullptr;
    PyObject* s_mb_py_meta = nullptr;
    PyObject* s_batch_compact_idx = nullptr;
    PyObject* s_is_batch_paged = nullptr;
    PyObject* s_batch_size = nullptr;
    PyObject* s__kv_lens_list = nullptr;
    PyObject* s_make_mask = nullptr;
    PyObject* s_length = nullptr;
    PyObject* s_kw_mask = nullptr;
    PyObject* s_kw_nb_arr = nullptr;
    PyObject* s_kw_bnb_arr = nullptr;
    PyObject* s_kw_compress_ratio = nullptr;
    PyObject* s_kw_token_budget = nullptr;
    PyObject* s_kw_kv_len_arr = nullptr;
    PyObject* s_kw_base_len_arr = nullptr;
    PyObject* s_kw_lp_arr = nullptr;
    // v16 fused ss_part & nopool attribute names
    PyObject* s__fast2_ss = nullptr;
    PyObject* s__fast2_pre_ss = nullptr;
    PyObject* s__final_ss = nullptr;
    PyObject* s__final_noinj = nullptr;
    PyObject* s__mb_dn_ss_fn = nullptr;
    PyObject* s__mb_att_pre_ss_fn = nullptr;
    PyObject* s__mb_idx_step_nopool_fn = nullptr;
    PyObject* s__mb_final_ss_fn = nullptr;
    PyObject* py_one = nullptr;
    PyObject* py_int[17] = {};
    PyObject* shape_1_B_m1[17] = {};
    PyObject* shape_B_1_m1[17] = {};
    PyObject* kwnames_qsa = nullptr;
    PyObject* kwnames_qsa_s = nullptr;
    PyObject* kwnames_qsa_tail_s = nullptr;
    PyObject* kwnames_flash = nullptr;
    PyObject* kwnames_mask = nullptr;
    PyObject* kwnames_qsa_mb = nullptr;
    PyObject* kwnames_flash_mb = nullptr;
    PyObject* slice_1[256] = {};
    PyObject* slice_4[256] = {};

    bool init() {
        auto mk = [](const char* s) -> PyObject* { return PyUnicode_InternFromString(s); };
        if (!(s_cache = mk("cache"))) return false;
        if (!(s_caches = mk("caches"))) return false;
        if (!(s_keys = mk("keys"))) return false;
        if (!(s_values = mk("values"))) return false;
        if (!(s_offset = mk("offset"))) return false;
        if (!(s_lengths = mk("lengths"))) return false;
        if (!(s_left_padding = mk("left_padding"))) return false;
        if (!(s_bits = mk("bits"))) return false;
        if (!(s_kv_tail = mk("_kv_tail"))) return false;
        if (!(s_update_and_fetch = mk("update_and_fetch"))) return false;
        if (!(s_is_q8_kv = mk("_is_q8_kv"))) return false;
        if (!(s_update_q8 = mk("update_q8"))) return false;
        if (!(s_kw_idx_vals_tail = mk("idx_vals_tail"))) return false;
        if (!(s_kw_base_blocks = mk("base_blocks"))) return false;
        if (!(s_kw_idx_stride = mk("idx_stride"))) return false;
        if (!(s_kw_keys_tail = mk("keys_tail"))) return false;
        if (!(s_kw_values_tail = mk("values_tail"))) return false;
        if (!(s_kw_base_len = mk("base_len"))) return false;
        if (!(s_compact_idx = mk("_is_compact_idx"))) return false;
        if (!(s_step_s1 = mk("step_s1"))) return false;
        if (!(s_is_live_paged = mk("_is_live_paged"))) return false;
        if (!(s_arena = mk("arena"))) return false;
        if (!(s_arena_k = mk("arena_k"))) return false;
        if (!(s_arena_v = mk("arena_v"))) return false;
        if (!(s_arena_idx = mk("arena_idx"))) return false;
        if (!(s_page_table = mk("page_table"))) return false;
        if (!(s_base_len = mk("base_len"))) return false;
        if (!(s_base_blocks = mk("base_blocks"))) return false;
        if (!(s_shape = mk("shape"))) return false;
        if (!(s_dtype = mk("dtype"))) return false;
        if (!(s_astype = mk("astype"))) return false;
        if (!(s_tolist = mk("tolist"))) return false;
        if (!(s__idx = mk("_idx"))) return false;
        if (!(s_right_padding = mk("_right_padding"))) return false;
        if (!(s_mb_tail = mk("_mb_tail"))) return false;
        if (!(s_mb_py_meta = mk("_mb_py_meta"))) return false;
        if (!(s_batch_compact_idx = mk("_is_batch_compact_idx"))) return false;
        if (!(s_is_batch_paged = mk("_is_batch_paged"))) return false;
        if (!(s_batch_size = mk("batch_size"))) return false;
        if (!(s__kv_lens_list = mk("_kv_lens_list"))) return false;
        if (!(s_make_mask = mk("make_mask"))) return false;
        if (!(s_length = mk("length"))) return false;
        if (!(s_kw_mask = mk("mask"))) return false;
        if (!(s_kw_nb_arr = mk("nb_arr"))) return false;
        if (!(s_kw_bnb_arr = mk("bnb_arr"))) return false;
        if (!(s_kw_compress_ratio = mk("compress_ratio"))) return false;
        if (!(s_kw_token_budget = mk("token_budget"))) return false;
        if (!(s_kw_kv_len_arr = mk("kv_len_arr"))) return false;
        if (!(s_kw_base_len_arr = mk("base_len_arr"))) return false;
        if (!(s_kw_lp_arr = mk("lp_arr"))) return false;
        if (!(s__fast2_ss = mk("_fast2_ss"))) return false;
        if (!(s__fast2_pre_ss = mk("_fast2_pre_ss"))) return false;
        if (!(s__final_ss = mk("_final_ss"))) return false;
        if (!(s__final_noinj = mk("_final_noinj"))) return false;
        if (!(s__mb_dn_ss_fn = mk("_mb_dn_ss_fn"))) return false;
        if (!(s__mb_att_pre_ss_fn = mk("_mb_att_pre_ss_fn"))) return false;
        if (!(s__mb_idx_step_nopool_fn = mk("_mb_idx_step_nopool_fn"))) return false;
        if (!(s__mb_final_ss_fn = mk("_mb_final_ss_fn"))) return false;
        if (!(py_one = PyLong_FromLong(1))) return false;
        for (int b = 0; b <= 16; ++b) {
            if (!(py_int[b] = PyLong_FromLong(b))) return false;
            if (b >= 1) {
                if (!(shape_1_B_m1[b] = Py_BuildValue("(iii)", 1, b, -1))) return false;
                if (!(shape_B_1_m1[b] = Py_BuildValue("(iii)", b, 1, -1))) return false;
            }
        }
        if (!(kwnames_qsa = PyTuple_Pack(2, s_kw_idx_vals_tail, s_kw_base_blocks))) return false;
        if (!(kwnames_qsa_s = PyTuple_Pack(1, s_kw_idx_stride))) return false;
        if (!(kwnames_qsa_tail_s = PyTuple_Pack(3, s_kw_idx_vals_tail, s_kw_base_blocks, s_kw_idx_stride))) return false;
        if (!(kwnames_flash = PyTuple_Pack(3, s_kw_keys_tail, s_kw_values_tail, s_kw_base_len))) return false;
        if (!(kwnames_mask = PyTuple_Pack(1, s_kw_mask))) return false;
        if (!(kwnames_qsa_mb = PyTuple_Pack(2, s_kw_nb_arr, s_kw_bnb_arr))) return false;
        if (!(kwnames_flash_mb = PyTuple_Pack(
                7, s_kw_keys_tail, s_kw_values_tail, s_kw_compress_ratio,
                s_kw_token_budget, s_kw_kv_len_arr, s_kw_base_len_arr, s_kw_lp_arr))) return false;

        PyRef slice_all(PySlice_New(Py_None, Py_None, Py_None));
        if (!slice_all) return false;
        for (int pos = 0; pos < 256; ++pos) {
            PyRef a(PyLong_FromLong(pos));
            if (!a) return false;
            PyRef b(PyLong_FromLong(pos + 1));
            if (!b) return false;
            PyRef sl1(PySlice_New(a.p, b.p, Py_None));
            if (!sl1) return false;
            slice_1[pos] = PyTuple_Pack(3, Py_Ellipsis, sl1.p, slice_all.p);
            if (!slice_1[pos]) return false;

            if (pos >= 3) {
                PyRef a4(PyLong_FromLong(pos - 3));
                if (!a4) return false;
                PyRef sl4(PySlice_New(a4.p, b.p, Py_None));
                if (!sl4) return false;
                slice_4[pos] = PyTuple_Pack(3, Py_Ellipsis, sl4.p, slice_all.p);
                if (!slice_4[pos]) return false;
            }
        }
        return true;
    }
};

static Interns G;

// Fast thread-local xoroshiro128+-style PRNG (zero Python/NumPy RNG overhead).
struct FastRng {
    uint64_t s0, s1;
    explicit FastRng(uint64_t seed) {
        auto sm = [](uint64_t& x) -> uint64_t {
            uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        uint64_t st = seed ? seed : 0x243f6a8885a308d3ULL;
        s0 = sm(st);
        s1 = sm(st);
    }
    inline uint64_t next_u64() {
        uint64_t x = s0, y = s1;
        uint64_t res = x + y;
        y ^= x;
        s0 = ((x << 55) | (x >> 9)) ^ y ^ (y << 14);
        s1 = (y << 36) | (y >> 28);
        return res;
    }
    inline float next_f32() {
        // Strictly in [0, 1) with 24-bit precision
        return static_cast<float>(next_u64() >> 40) * 5.9604644775390625e-8f;
    }
    inline double next_f64() {
        // Strictly in [0, 1) with 53-bit IEEE-754 precision
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

static inline FastRng* get_tl_rng() {
    static thread_local FastRng tl_rng = []() {
        uint64_t seed = 0;
        arc4random_buf(&seed, sizeof(seed));
        return FastRng(seed);
    }();
    return &tl_rng;
}

// Helper to silence -Wcast-function-type-mismatch cleanly for METH_FASTCALL entries.
template <typename Fn>
static inline PyCFunction as_pycfunc(Fn fn) {
    return reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)(void)>(fn));
}

// Refcount-safe list element replacement (PyList_SET_ITEM steals ref without decrefing old item!).
static inline void list_replace_item(PyObject* list, Py_ssize_t idx, PyObject* new_val) {
    PyObject* old_val = PyList_GET_ITEM(list, idx);
    Py_INCREF(new_val);
    PyList_SET_ITEM(list, idx, new_val);
    Py_XDECREF(old_val);
}

// =========================================================================
// 0. SeededRng — lightweight per-generation native xoroshiro128+ PRNG
//    Seeded from mx.random so request `seed` is reproducible per backend
//    with zero NumPy/Python overhead on every speculative verify step.
// =========================================================================

struct SeededRngObj {
    PyObject_HEAD
    FastRng rng;
};

static int seeded_rng_init(SeededRngObj* self, PyObject* args, PyObject* /*kwds*/) {
    unsigned long long s0 = 0, s1 = 0;
    if (!PyArg_ParseTuple(args, "KK", &s0, &s1)) return -1;
    uint64_t mix = static_cast<uint64_t>(s0) ^ (static_cast<uint64_t>(s1) * 0x9e3779b97f4a7c15ULL);
    self->rng = FastRng(mix);
    if (s1) self->rng.s1 ^= static_cast<uint64_t>(s1);
    if (self->rng.s0 == 0 && self->rng.s1 == 0) self->rng.s0 = 0x243f6a8885a308d3ULL;
    return 0;
}

static PyObject* seeded_rng_uniform(SeededRngObj* self, PyObject* /*args*/) {
    return PyFloat_FromDouble(self->rng.next_f64());
}

static PyMethodDef seeded_rng_methods[] = {
    {"uniform", reinterpret_cast<PyCFunction>(seeded_rng_uniform), METH_NOARGS,
     "Return the next uniform float in [0.0, 1.0) from xoroshiro128+."},
    {nullptr, nullptr, 0, nullptr},
};

static PyTypeObject SeededRngType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "_qwen4_native.SeededRng",
    .tp_basicsize = sizeof(SeededRngObj),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Lightweight native xoroshiro128+ PRNG seeded from mx.random for reproducible verify.",
    .tp_methods = seeded_rng_methods,
    .tp_init = reinterpret_cast<initproc>(seeded_rng_init),
    .tp_new = PyType_GenericNew,
};

// =========================================================================
// 1. pin_pcores() — Apple Silicon Performance-core QoS scheduling hint
// =========================================================================

static PyObject* py_pin_pcores(PyObject* /*self*/, PyObject* /*args*/) {
    int rc = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    return PyLong_FromLong(rc);
}

// =========================================================================
// 2. FastPromptLookup — 4 MiB L2-resident open-addressed 3-gram & 5-gram table
// =========================================================================

constexpr int32_t HT_BITS = 18;
constexpr int32_t HT_SIZE = 1 << HT_BITS;  // 262,144 slots x 8 B = 2.0 MiB per table
constexpr uint32_t HT_MASK = static_cast<uint32_t>(HT_SIZE - 1);
constexpr int32_t MAX_INDEX_TOKENS = 65536;
constexpr int32_t REBUILD_LIMIT = 131072;

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t hash3(int32_t a, int32_t b, int32_t c) {
    uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94d049bb133111ebULL);
    return mix64(k);
}

static inline uint64_t hash5(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e) {
    uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94d049bb133111ebULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0x2545f4914f6cdd1dULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(e)) * 0x517cc1b727220a95ULL);
    return mix64(k);
}

struct FastPromptLookupObj {
    PyObject_HEAD
    int32_t* h;
    int32_t n;
    int32_t cap;
    uint32_t* tags3;
    int32_t* vals3;
    uint32_t* tags5;
    int32_t* vals5;
};

static inline void ht3_insert(const int32_t* __restrict h, int32_t pos,
                              uint32_t* __restrict tags, int32_t* __restrict vals) {
    int32_t a = h[pos - 3], b = h[pos - 2], c = h[pos - 1];
    uint64_t hv = hash3(a, b, c);
    uint32_t tag = static_cast<uint32_t>(hv >> 32) | 1u;
    uint32_t s = static_cast<uint32_t>(hv) & HT_MASK;
    while (vals[s] >= 0) {
        if (tags[s] == tag) {
            int32_t p = vals[s];
            if (h[p - 3] == a && h[p - 2] == b && h[p - 1] == c) {
                vals[s] = pos;
                return;
            }
        }
        s = (s + 1u) & HT_MASK;
    }
    tags[s] = tag;
    vals[s] = pos;
}

static inline void ht5_insert(const int32_t* __restrict h, int32_t pos,
                              uint32_t* __restrict tags, int32_t* __restrict vals) {
    int32_t a = h[pos - 5], b = h[pos - 4], c = h[pos - 3], d = h[pos - 2], e = h[pos - 1];
    uint64_t hv = hash5(a, b, c, d, e);
    uint32_t tag = static_cast<uint32_t>(hv >> 32) | 1u;
    uint32_t s = static_cast<uint32_t>(hv) & HT_MASK;
    while (vals[s] >= 0) {
        if (tags[s] == tag) {
            int32_t p = vals[s];
            if (h[p - 5] == a && h[p - 4] == b && h[p - 3] == c && h[p - 2] == d && h[p - 1] == e) {
                vals[s] = pos;
                return;
            }
        }
        s = (s + 1u) & HT_MASK;
    }
    tags[s] = tag;
    vals[s] = pos;
}

static void pl_rebuild(FastPromptLookupObj* self) {
    std::memset(self->vals3, 0xFF, static_cast<size_t>(HT_SIZE) * sizeof(int32_t));
    std::memset(self->vals5, 0xFF, static_cast<size_t>(HT_SIZE) * sizeof(int32_t));
    const int32_t n = self->n;
    for (int32_t i = 3; i < n; ++i) ht3_insert(self->h, i, self->tags3, self->vals3);
    for (int32_t i = 5; i < n; ++i) ht5_insert(self->h, i, self->tags5, self->vals5);
}

static void pl_dealloc(FastPromptLookupObj* self) {
    std::free(self->h);
    std::free(self->tags3);
    std::free(self->vals3);
    std::free(self->tags5);
    std::free(self->vals5);
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static int pl_init(FastPromptLookupObj* self, PyObject* args, PyObject* kwds) {
    static const char* kwlist[] = {"tokens", nullptr};
    PyObject* seq_obj = nullptr;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O", const_cast<char**>(kwlist), &seq_obj)) {
        return -1;
    }
    std::free(self->h); std::free(self->tags3); std::free(self->vals3); std::free(self->tags5); std::free(self->vals5);
    self->h = nullptr; self->tags3 = nullptr; self->vals3 = nullptr; self->tags5 = nullptr; self->vals5 = nullptr;
    self->n = 0;
    self->cap = REBUILD_LIMIT + 4096;
    self->h = static_cast<int32_t*>(std::malloc(static_cast<size_t>(self->cap) * sizeof(int32_t)));
    self->tags3 = static_cast<uint32_t*>(std::malloc(static_cast<size_t>(HT_SIZE) * sizeof(uint32_t)));
    self->vals3 = static_cast<int32_t*>(std::malloc(static_cast<size_t>(HT_SIZE) * sizeof(int32_t)));
    self->tags5 = static_cast<uint32_t*>(std::malloc(static_cast<size_t>(HT_SIZE) * sizeof(uint32_t)));
    self->vals5 = static_cast<int32_t*>(std::malloc(static_cast<size_t>(HT_SIZE) * sizeof(int32_t)));
    if (!self->h || !self->tags3 || !self->vals3 || !self->tags5 || !self->vals5) {
        PyErr_NoMemory();
        return -1;
    }
    // Initialize hash value tables immediately so a failed re-__init__ never leaves uninitialized entries.
    std::memset(self->vals3, 0xFF, static_cast<size_t>(HT_SIZE) * sizeof(int32_t));
    std::memset(self->vals5, 0xFF, static_cast<size_t>(HT_SIZE) * sizeof(int32_t));

    // Fast path: PEP 3118 int32/int64 buffer (e.g., numpy array or mx.array)
    {
        PyBufferGuard guard;
        if (guard.acquire(seq_obj, PyBUF_FULL_RO) == 0) {
            const Py_buffer& view = guard.view;
            bool ok_buf = (view.ndim == 1 && PyBuffer_IsContiguous(&view, 'C') && view.format);
            if (ok_buf && (std::strcmp(view.format, "i") == 0 || std::strcmp(view.format, "l") == 0 ||
                           std::strcmp(view.format, "q") == 0)) {
                Py_ssize_t total = view.shape[0];
                Py_ssize_t start = (total > MAX_INDEX_TOKENS) ? (total - MAX_INDEX_TOKENS) : 0;
                int32_t n = static_cast<int32_t>(total - start);
                self->n = n;
                if (n > 0) {
                    if (std::strcmp(view.format, "i") == 0) {
                        const int32_t* src = static_cast<const int32_t*>(view.buf) + start;
                        std::memcpy(self->h, src, static_cast<size_t>(n) * sizeof(int32_t));
                    } else {
                        const int64_t* src = static_cast<const int64_t*>(view.buf) + start;
                        for (int32_t i = 0; i < n; ++i) self->h[i] = static_cast<int32_t>(src[i]);
                    }
                }
                guard.release();
                pl_rebuild(self);
                return 0;
            }
        }
    }
    PyErr_Clear();

    // General Python sequence (list/tuple): keep self->n = 0 until every item parses
    // and pl_rebuild() populates the hash tables so a failed __init__ never leaves n > 0
    // over uninitialised tables.
    PyRef fast(PySequence_Fast(seq_obj, "tokens must be a sequence"));
    if (!fast) { self->n = 0; return -1; }
    Py_ssize_t total = PySequence_Fast_GET_SIZE(fast.p);
    PyObject** items = PySequence_Fast_ITEMS(fast.p);
    Py_ssize_t start = (total > MAX_INDEX_TOKENS) ? (total - MAX_INDEX_TOKENS) : 0;
    int32_t n = static_cast<int32_t>(total - start);
    self->n = 0;
    for (int32_t i = 0; i < n; ++i) {
        long v = PyLong_AsLong(items[start + i]);
        if (v == -1 && PyErr_Occurred()) return -1;
        self->h[i] = static_cast<int32_t>(v);
    }
    self->n = n;
    pl_rebuild(self);
    return 0;
}

static PyObject* pl_append(FastPromptLookupObj* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) {
        PyErr_SetString(PyExc_TypeError, "append() takes exactly 1 argument");
        return nullptr;
    }
    long v = PyLong_AsLong(args[0]);
    if (v == -1 && PyErr_Occurred()) return nullptr;
    if (!self->h) {
        PyErr_SetString(PyExc_RuntimeError, "FastPromptLookup is not initialised");
        return nullptr;
    }
    if (self->n >= REBUILD_LIMIT) {
        std::memmove(self->h, self->h + (self->n - MAX_INDEX_TOKENS),
                     static_cast<size_t>(MAX_INDEX_TOKENS) * sizeof(int32_t));
        self->n = MAX_INDEX_TOKENS;
        pl_rebuild(self);
    }
    int32_t pos = self->n;
    self->h[pos] = static_cast<int32_t>(v);
    self->n = pos + 1;
    if (pos >= 3) ht3_insert(self->h, pos, self->tags3, self->vals3);
    if (pos >= 5) ht5_insert(self->h, pos, self->tags5, self->vals5);
    Py_RETURN_NONE;
}

static PyObject* pl_draft(FastPromptLookupObj* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) {
        PyErr_SetString(PyExc_TypeError, "draft() takes exactly 1 argument");
        return nullptr;
    }
    long k = 0;
    if (!parse_long_strict(args[0], k)) return nullptr;
    const int32_t n = self->n;
    if (!self->h || n < 3 || k <= 0) return PyList_New(0);

    const int32_t* h = self->h;
    int32_t c = -1;
    if (n >= 5) {
        int32_t a = h[n - 5], b = h[n - 4], cc = h[n - 3], d = h[n - 2], e = h[n - 1];
        uint64_t hv = hash5(a, b, cc, d, e);
        uint32_t tag = static_cast<uint32_t>(hv >> 32) | 1u;
        uint32_t s = static_cast<uint32_t>(hv) & HT_MASK;
        while (self->vals5[s] >= 0) {
            if (self->tags5[s] == tag) {
                int32_t p = self->vals5[s];
                if (h[p - 5] == a && h[p - 4] == b && h[p - 3] == cc && h[p - 2] == d && h[p - 1] == e) {
                    c = p;
                    break;
                }
            }
            s = (s + 1u) & HT_MASK;
        }
    }
    if (c < 0) {
        int32_t a = h[n - 3], b = h[n - 2], cc = h[n - 1];
        uint64_t hv = hash3(a, b, cc);
        uint32_t tag = static_cast<uint32_t>(hv >> 32) | 1u;
        uint32_t s = static_cast<uint32_t>(hv) & HT_MASK;
        while (self->vals3[s] >= 0) {
            if (self->tags3[s] == tag) {
                int32_t p = self->vals3[s];
                if (h[p - 3] == a && h[p - 2] == b && h[p - 1] == cc) {
                    c = p;
                    break;
                }
            }
            s = (s + 1u) & HT_MASK;
        }
    }
    if (c < 0 || c >= n) return PyList_New(0);
    int32_t avail = n - c;
    int32_t len = (k < static_cast<long>(avail)) ? static_cast<int32_t>(k) : avail;
    PyObject* out = PyList_New(len);
    if (!out) return nullptr;
    for (int32_t i = 0; i < len; ++i) {
        PyObject* num = PyLong_FromLong(h[c + i]);
        if (!num) { Py_DECREF(out); return nullptr; }
        PyList_SET_ITEM(out, i, num);
    }
    return out;
}

static PyObject* pl_draft_after_5(FastPromptLookupObj* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "draft_after_5() takes exactly 2 arguments (tok, k)");
        return nullptr;
    }
    long tok = 0, k = 0;
    if (!parse_long_strict(args[0], tok)) return nullptr;
    if (!parse_long_strict(args[1], k)) return nullptr;
    const int32_t n = self->n;
    if (!self->h || n < 4 || k <= 0) return PyList_New(0);

    const int32_t* h = self->h;
    int32_t a = h[n - 4], b = h[n - 3], cc = h[n - 2], d = h[n - 1], e = static_cast<int32_t>(tok);
    uint64_t hv = hash5(a, b, cc, d, e);
    uint32_t tag = static_cast<uint32_t>(hv >> 32) | 1u;
    uint32_t s = static_cast<uint32_t>(hv) & HT_MASK;
    int32_t c = -1;
    while (self->vals5[s] >= 0) {
        if (self->tags5[s] == tag) {
            int32_t p = self->vals5[s];
            if (h[p - 5] == a && h[p - 4] == b && h[p - 3] == cc && h[p - 2] == d && h[p - 1] == e) {
                c = p;
                break;
            }
        }
        s = (s + 1u) & HT_MASK;
    }
    if (c < 0 || c >= n) return PyList_New(0);
    int32_t avail = n - c;
    int32_t len = (k < static_cast<long>(avail)) ? static_cast<int32_t>(k) : avail;
    PyObject* out = PyList_New(len);
    if (!out) return nullptr;
    for (int32_t i = 0; i < len; ++i) {
        PyObject* num = PyLong_FromLong(h[c + i]);
        if (!num) { Py_DECREF(out); return nullptr; }
        PyList_SET_ITEM(out, i, num);
    }
    return out;
}

static PyMethodDef pl_methods[] = {
    {"append", as_pycfunc(pl_append), METH_FASTCALL, "Append token to L2 n-gram table."},
    {"draft", as_pycfunc(pl_draft), METH_FASTCALL, "Draft up to k continuation tokens."},
    {"draft_after_5", as_pycfunc(pl_draft_after_5), METH_FASTCALL, "Draft up to k tokens following 5-gram (h[-4:], tok) without mutating history."},
    {nullptr, nullptr, 0, nullptr},
};

static PyTypeObject FastPromptLookupType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "_qwen4_native.FastPromptLookup",
    .tp_basicsize = sizeof(FastPromptLookupObj),
    .tp_dealloc = reinterpret_cast<destructor>(pl_dealloc),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "L2-cache-resident flat open-addressed 3-gram & 5-gram prompt lookup table.",
    .tp_methods = pl_methods,
    .tp_init = reinterpret_cast<initproc>(pl_init),
    .tp_new = PyType_GenericNew,
};

// =========================================================================
// 3. ARMv8.2-FP16 NEON + Cody-Waite float32x4_t exp + Apple GCD Speculative Accept
// =========================================================================

struct Cand { int32_t idx; float val; };

static int cmp_cand_desc(const void* a, const void* b) {
    float va = static_cast<const Cand*>(a)->val, vb = static_cast<const Cand*>(b)->val;
    if (va < vb) return 1;
    if (va > vb) return -1;
    return (static_cast<const Cand*>(a)->idx > static_cast<const Cand*>(b)->idx) ? 1 : -1;
}

static inline float32x4_t neon_exp_f32x4(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vfmsq_f32(x, fx, ln2_hi);
    r = vfmsq_f32(r, fx, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t n = vcvtq_s32_f32(fx);
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

static inline int32_t neon_argmax_f16_row(const _Float16* __restrict a, int32_t V) {
    int32_t i = 0;
    float16x8_t vmax = vdupq_n_f16(static_cast<_Float16>(-INFINITY));
    for (; i + 32 <= V; i += 32) {
        float16x8_t v0 = vld1q_f16(reinterpret_cast<const __fp16*>(a + i));
        float16x8_t v1 = vld1q_f16(reinterpret_cast<const __fp16*>(a + i + 8));
        float16x8_t v2 = vld1q_f16(reinterpret_cast<const __fp16*>(a + i + 16));
        float16x8_t v3 = vld1q_f16(reinterpret_cast<const __fp16*>(a + i + 24));
        vmax = vmaxq_f16(vmax, vmaxq_f16(vmaxq_f16(v0, v1), vmaxq_f16(v2, v3)));
    }
    float m = static_cast<float>(vmaxvq_f16(vmax));
    for (; i < V; ++i) {
        float x = static_cast<float>(a[i]);
        if (std::isnan(x)) return -1;
        if (x > m) m = x;
    }
    if (!std::isfinite(m)) return -1;
    _Float16 mh = static_cast<_Float16>(m);
    float16x8_t vm = vdupq_n_f16(mh);
    for (int32_t j = 0; j + 8 <= V; j += 8) {
        float16x8_t v = vld1q_f16(reinterpret_cast<const __fp16*>(a + j));
        uint16x8_t nan_mask = vmvnq_u16(vceqq_f16(v, v));
        if (vmaxvq_u16(nan_mask)) return -1;
        uint16x8_t eq = vceqq_f16(v, vm);
        if (vmaxvq_u16(eq)) {
            for (int32_t k = 0; k < 8; ++k) {
                if (a[j + k] == mh) return j + k;
            }
        }
    }
    for (int32_t j = (V & ~7); j < V; ++j) {
        if (a[j] == mh) return j;
    }
    return 0;
}

static int neon_eval_sampled_row(
    const _Float16* __restrict logits, int32_t V,
    float temp, float top_p, float min_p, int32_t min_keep, int32_t top_k,
    int32_t draft_tok, float u_accept, float u_sample,
    int32_t* out_accepted, int32_t* out_sample_tok, float* out_lse, float* out_pd
) {
    int32_t i = 0;
    float16x8_t vmax = vdupq_n_f16(static_cast<_Float16>(-INFINITY));
    for (; i + 32 <= V; i += 32) {
        float16x8_t v0 = vld1q_f16(reinterpret_cast<const __fp16*>(logits + i));
        float16x8_t v1 = vld1q_f16(reinterpret_cast<const __fp16*>(logits + i + 8));
        float16x8_t v2 = vld1q_f16(reinterpret_cast<const __fp16*>(logits + i + 16));
        float16x8_t v3 = vld1q_f16(reinterpret_cast<const __fp16*>(logits + i + 24));
        vmax = vmaxq_f16(vmax, vmaxq_f16(vmaxq_f16(v0, v1), vmaxq_f16(v2, v3)));
    }
    float m = static_cast<float>(vmaxvq_f16(vmax));
    for (; i < V; ++i) {
        float x = static_cast<float>(logits[i]);
        if (std::isnan(x)) return 0;
        if (x > m) m = x;
    }
    if (!std::isfinite(m)) return 0;

    float tc_f = m - 10.0f;
    bool topp_on = (top_p > 0.0f && top_p < 1.0f);
    if (min_p > 0.0f) {
        float lm = m + std::log(min_p) - 1e-4f;
        if (min_keep <= 1) tc_f = lm;
        else if (!topp_on && lm < tc_f) tc_f = lm;
    }
    // Z prefilter skips logits below m - 20 (each contributes <= e^-20 ~= 2.06e-9,
    // so omitted tail mass is bounded by V * e^-20 <= 5.1e-4 at V = 248,320).
    if (tc_f < m - 20.0f) return 0;  // below Z prefilter -> GPU path
    _Float16 thr_z = static_cast<_Float16>(m - 20.0f);
    _Float16 thr_c = static_cast<_Float16>(tc_f);
    float thr_z_f = static_cast<float>(thr_z);
    float16x8_t vtz = vdupq_n_f16(thr_z);
    float16x8_t vtc = vdupq_n_f16(thr_c);
    float32x4_t vm4 = vdupq_n_f32(m);
    float32x4_t z_acc0 = vdupq_n_f32(0.0f);
    float32x4_t z_acc1 = vdupq_n_f32(0.0f);

    double cand_sum = 0.0;
    Cand cands[4096];
    int32_t nc = 0;

    int32_t j = 0;
    for (; j + 8 <= V; j += 8) {
        float16x8_t v = vld1q_f16(reinterpret_cast<const __fp16*>(logits + j));
        uint16x8_t nan_mask = vmvnq_u16(vceqq_f16(v, v));
        if (vmaxvq_u16(nan_mask)) return 0;
        uint16x8_t gz = vcgeq_f16(v, vtz);
        if (vmaxvq_u16(gz)) {
            float32x4_t lo = vsubq_f32(vcvt_f32_f16(vget_low_f16(v)), vm4);
            float32x4_t hi = vsubq_f32(vcvt_f32_f16(vget_high_f16(v)), vm4);
            z_acc0 = vaddq_f32(z_acc0, neon_exp_f32x4(lo));
            z_acc1 = vaddq_f32(z_acc1, neon_exp_f32x4(hi));
            uint16x8_t gc = vcgeq_f16(v, vtc);
            if (vmaxvq_u16(gc)) {
                for (int32_t k = 0; k < 8; ++k) {
                    float x = static_cast<float>(logits[j + k]);
                    if (x >= tc_f) {
                        if (nc >= 4096) return 0;
                        cands[nc].idx = j + k;
                        cands[nc].val = x;
                        cand_sum += static_cast<double>(std::exp(x - m));
                        nc++;
                    }
                }
            }
        }
    }
    double Z = static_cast<double>(vaddvq_f32(vaddq_f32(z_acc0, z_acc1)));
    for (; j < V; ++j) {
        float x = static_cast<float>(logits[j]);
        if (std::isnan(x)) return 0;
        if (x >= thr_z_f) {
            float e = std::exp(x - m);
            Z += static_cast<double>(e);
            if (x >= tc_f) {
                if (nc >= 4096) return 0;
                cands[nc].idx = j;
                cands[nc].val = x;
                cand_sum += static_cast<double>(e);
                nc++;
            }
        }
    }
    if (!(Z > 0.0) || !std::isfinite(Z) || nc == 0) return 0;
    *out_lse = m + std::log(static_cast<float>(Z));

    if (min_p <= 0.0f || min_keep > 1) {
        if (topp_on && cand_sum < static_cast<double>(top_p) * Z) return 0;
        // When top_p is active and cand_sum >= top_p * Z, every surviving token is already
        // in cands; top_k can only shrink the surviving set, so nc < top_k is still exact!
        if (top_k > 0 && nc < top_k && !topp_on) return 0;
        if (min_p > 0.0f && nc < min_keep) return 0;
        if (!topp_on && min_p <= 0.0f && top_k <= 0) {
            if (temp > 1.0f || (Z - cand_sum) / Z > 1e-6) return 0;
        }
    }

    std::qsort(cands, static_cast<size_t>(nc), sizeof(Cand), cmp_cand_desc);

    int32_t keep = nc;
    if (top_p > 0.0f && top_p < 1.0f) {
        double mass_above = 0.0;
        double thresh_mass = static_cast<double>(top_p) * Z;
        int32_t k_last = 0;
        for (int32_t k = 0; k < keep; ++k) {
            if (mass_above < thresh_mass) k_last = k;
            else break;
            mass_above += std::exp(static_cast<double>(cands[k].val - m));
        }
        float thr_val = cands[k_last].val;
        int32_t k_end = k_last + 1;
        while (k_end < keep && cands[k_end].val >= thr_val) k_end++;
        keep = k_end;
    }
    if (min_p > 0.0f) {
        float lmin = m + std::log(min_p);
        int32_t k_end = 0;
        while (k_end < keep && (k_end < min_keep || cands[k_end].val >= lmin)) k_end++;
        keep = (k_end < 1) ? 1 : k_end;
    }
    if (top_k > 0 && keep > top_k) keep = top_k;

    float inv_t = 1.0f / temp;
    float p_arr[4096];
    float max_kept = cands[0].val;
    double Zt = 0.0;
    int32_t draft_pos = -1;
    for (int32_t k = 0; k < keep; ++k) {
        float w = std::exp((cands[k].val - max_kept) * inv_t);
        p_arr[k] = w;
        Zt += static_cast<double>(w);
        if (cands[k].idx == draft_tok) draft_pos = k;
    }
    if (!(Zt > 0.0) || !std::isfinite(Zt)) return 0;

    float pd = (draft_tok >= 0 && draft_pos >= 0) ? static_cast<float>(p_arr[draft_pos] / Zt) : 0.0f;
    if (out_pd) *out_pd = pd;

    if (draft_tok >= 0) {
        if (u_accept < pd) {
            *out_accepted = 1;
            *out_sample_tok = draft_tok;
            return 1;
        }
        *out_accepted = 0;
        if (draft_pos >= 0) {
            Zt -= static_cast<double>(p_arr[draft_pos]);
            p_arr[draft_pos] = 0.0f;
            if (!(Zt > 0.0)) return 0;
        }
    } else {
        *out_accepted = 0;
    }

    double target = static_cast<double>(u_sample) * Zt;
    double acc = 0.0;
    int32_t chosen = -1;
    for (int32_t k = 0; k < keep; ++k) {
        if (p_arr[k] > 0.0f) {
            chosen = cands[k].idx;
            acc += static_cast<double>(p_arr[k]);
            if (acc >= target) break;
        }
    }
    if (chosen < 0) return 0;
    *out_sample_tok = chosen;
    return 1;
}

// neon_accept(logits_buf, drafts_seq, temp, top_p, min_p, min_keep, top_k,
//             u_accepts=None, u_samples=None, return_pds=False, rng=None)
// When temp == 0.0 -> greedy mode!
// Directly reads MLX unified memory via PEP 3118 PyObject_GetBuffer (zero copy, zero NumPy!).
// Return values:
//   - None: row 0 fell back (nothing accepted yet)
//   - (m, None, None) [or 4-tuple with None]: rows 0..m-1 accepted exactly on CPU, row m fell back
//     (caller MUST keep those m accepted drafts and run GPU _accept ONLY on rows[m:], drafts[m:]!)
//   - (m, final_tok, lses_list) [or + pds_list]: full batch decided exactly on CPU.
static PyObject* py_neon_accept(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 7 || nargs > 11) {
        PyErr_SetString(PyExc_TypeError, "neon_accept expects 7..11 positional arguments");
        return nullptr;
    }
    PyObject* logits_obj = args[0];
    PyObject* drafts_obj = args[1];
    double temp_d = 0.0, top_p_d = 0.0, min_p_d = 0.0;
    long min_keep_l = 0, top_k_l = 0;
    if (!parse_double_strict(args[2], temp_d)) return nullptr;
    if (!parse_double_strict(args[3], top_p_d)) return nullptr;
    if (!parse_double_strict(args[4], min_p_d)) return nullptr;
    if (!parse_long_strict(args[5], min_keep_l)) return nullptr;
    if (!parse_long_strict(args[6], top_k_l)) return nullptr;
    float temp = static_cast<float>(temp_d);
    float top_p = static_cast<float>(top_p_d);
    float min_p = static_cast<float>(min_p_d);
    int32_t min_keep = static_cast<int32_t>(min_keep_l);
    int32_t top_k = static_cast<int32_t>(top_k_l);
    PyObject* ua_obj = (nargs > 7) ? args[7] : Py_None;
    PyObject* us_obj = (nargs > 8) ? args[8] : Py_None;
    bool return_pds = false;
    if (nargs > 9 && !parse_bool_strict(args[9], return_pds)) return nullptr;
    PyObject* rng_obj = (nargs > 10) ? args[10] : Py_None;

    PyBufferGuard view_guard;
    if (view_guard.acquire(logits_obj, PyBUF_FULL_RO) != 0) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    const Py_buffer& view = view_guard.view;
    if (!view.buf || view.ndim != 2 || !PyBuffer_IsContiguous(&view, 'C') || !view.format || std::strcmp(view.format, "e") != 0) {
        Py_RETURN_NONE;
    }
    if (view.shape[0] <= 0 || view.shape[0] > 64 || view.shape[1] <= 0 || view.shape[1] > INT32_MAX) {
        Py_RETURN_NONE;
    }
    int32_t S = static_cast<int32_t>(view.shape[0]);
    int32_t V = static_cast<int32_t>(view.shape[1]);

    PyRef fast_d(PySequence_Fast(drafts_obj, "drafts must be a sequence"));
    if (!fast_d) return nullptr;
    Py_ssize_t n_sz = PySequence_Fast_GET_SIZE(fast_d.p);
    if (n_sz < 0 || static_cast<Py_ssize_t>(S) != n_sz + 1) {
        Py_RETURN_NONE;
    }
    int32_t n = static_cast<int32_t>(n_sz);
    int32_t drafts[64];
    PyObject** d_items = PySequence_Fast_ITEMS(fast_d.p);
    for (int32_t i = 0; i < n; ++i) {
        long dv = 0;
        if (!parse_long_strict(d_items[i], dv)) return nullptr;
        drafts[i] = static_cast<int32_t>(dv);
    }

    const _Float16* logits = static_cast<const _Float16*>(view.buf);

    // Greedy path (temp == 0.0)
    if (temp == 0.0f) {
        int32_t m = n;
        int32_t final_tok = 0;
        bool ok = true;
        Py_BEGIN_ALLOW_THREADS
        for (int32_t r = 0; r < n; ++r) {
            int32_t tok = neon_argmax_f16_row(logits + static_cast<size_t>(r) * static_cast<size_t>(V), V);
            if (tok < 0) { ok = false; break; }
            if (tok != drafts[r]) { m = r; final_tok = tok; break; }
        }
        if (ok && m == n) {
            int32_t bonus = neon_argmax_f16_row(logits + static_cast<size_t>(n) * static_cast<size_t>(V), V);
            if (bonus < 0) ok = false;
            else final_tok = bonus;
        }
        Py_END_ALLOW_THREADS
        view_guard.release();
        if (!ok) Py_RETURN_NONE;
        if (!return_pds) return Py_BuildValue("(iiO)", m, final_tok, Py_None);
        return Py_BuildValue("(iiOO)", m, final_tok, Py_None, Py_None);
    }
    if (!(temp > 0.0f) || !std::isfinite(temp) || std::isnan(top_p) || std::isnan(min_p)) {
        Py_RETURN_NONE;
    }

    FastRng* rng_ptr = nullptr;
    if (rng_obj == Py_None) {
        rng_ptr = get_tl_rng();
    } else if (Py_IS_TYPE(rng_obj, &SeededRngType)) {
        rng_ptr = &reinterpret_cast<SeededRngObj*>(rng_obj)->rng;
        if (rng_ptr->s0 == 0 && rng_ptr->s1 == 0) rng_ptr->s0 = 0x243f6a8885a308d3ULL;
    } else {
        PyErr_SetString(PyExc_TypeError, "rng must be a SeededRng or None");
        return nullptr;
    }

    float u_acc[64], u_samp[64];
    if (ua_obj != Py_None) {
        PyBufferGuard uav_guard;
        if (uav_guard.acquire(ua_obj, PyBUF_FULL_RO) == 0 && uav_guard.view.ndim == 1 &&
            PyBuffer_IsContiguous(&uav_guard.view, 'C') && uav_guard.view.format &&
            std::strcmp(uav_guard.view.format, "f") == 0 && uav_guard.view.shape[0] >= n) {
            if (n > 0) std::memcpy(u_acc, uav_guard.view.buf, static_cast<size_t>(n) * sizeof(float));
            uav_guard.release();
        } else {
            uav_guard.release();
            PyErr_Clear();
            PyRef fua(PySequence_Fast(ua_obj, "u_accepts must be a sequence"));
            if (!fua) return nullptr;
            if (PySequence_Fast_GET_SIZE(fua.p) < n) {
                PyErr_SetString(PyExc_ValueError, "u_accepts is shorter than drafts");
                return nullptr;
            }
            for (int32_t i = 0; i < n; ++i) {
                double v = 0.0;
                if (!parse_double_strict(PySequence_Fast_GET_ITEM(fua.p, i), v)) return nullptr;
                u_acc[i] = static_cast<float>(v);
            }
        }
    } else {
        for (int32_t i = 0; i < n; ++i) u_acc[i] = rng_ptr->next_f32();
    }
    if (us_obj != Py_None) {
        PyBufferGuard usv_guard;
        if (usv_guard.acquire(us_obj, PyBUF_FULL_RO) == 0 && usv_guard.view.ndim == 1 &&
            PyBuffer_IsContiguous(&usv_guard.view, 'C') && usv_guard.view.format &&
            std::strcmp(usv_guard.view.format, "f") == 0 && usv_guard.view.shape[0] >= S) {
            std::memcpy(u_samp, usv_guard.view.buf, static_cast<size_t>(S) * sizeof(float));
            usv_guard.release();
        } else {
            usv_guard.release();
            PyErr_Clear();
            PyRef fus(PySequence_Fast(us_obj, "u_samples must be a sequence"));
            if (!fus) return nullptr;
            if (PySequence_Fast_GET_SIZE(fus.p) < S) {
                PyErr_SetString(PyExc_ValueError, "u_samples is shorter than the number of rows");
                return nullptr;
            }
            for (int32_t i = 0; i < S; ++i) {
                double v = 0.0;
                if (!parse_double_strict(PySequence_Fast_GET_ITEM(fus.p, i), v)) return nullptr;
                u_samp[i] = static_cast<float>(v);
            }
        }
    } else {
        for (int32_t i = 0; i < S; ++i) u_samp[i] = rng_ptr->next_f32();
    }

    int32_t out_m = 0, out_final = 0;
    float out_lses[64], out_pds[64];
    int ok = 0;

    Py_BEGIN_ALLOW_THREADS
    int32_t acc0 = 0, samp0 = 0;
    float lse0 = 0.0f, pd0 = 0.0f;
    int ok0 = neon_eval_sampled_row(
        logits, V, temp, top_p, min_p, min_keep, top_k,
        (n > 0) ? drafts[0] : -1, (n > 0) ? u_acc[0] : 0.0f, u_samp[0],
        &acc0, &samp0, &lse0, &pd0
    );
    if (ok0) {
        out_lses[0] = lse0;
        out_pds[0] = pd0;
        if (n == 0 || !acc0) {
            out_m = 0; out_final = samp0; ok = 1;
        } else {
            int32_t oks[64], accs[64], samps[64];
            float lses[64], pds[64];
            int32_t* p_oks = oks;
            int32_t* p_accs = accs;
            int32_t* p_samps = samps;
            float* p_lses = lses;
            float* p_pds = pds;
            const int32_t* p_drafts = drafts;
            const float* p_ua = u_acc;
            const float* p_us = u_samp;

            std::atomic<int32_t> first_stop(S);
            auto* p_stop = &first_stop;
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            dispatch_apply(static_cast<size_t>(S - 1), q, ^(size_t idx) {
                int32_t r = static_cast<int32_t>(idx) + 1;
                if (r > p_stop->load(std::memory_order_relaxed)) {
                    p_oks[r] = 0; p_accs[r] = 0; p_samps[r] = 0; p_lses[r] = 0.0f; p_pds[r] = 0.0f;
                    return;
                }
                int32_t dtok = (r < n) ? p_drafts[r] : -1;
                float ua = (r < n) ? p_ua[r] : 0.0f;
                int rok = neon_eval_sampled_row(
                    logits + static_cast<size_t>(r) * static_cast<size_t>(V), V,
                    temp, top_p, min_p, min_keep, top_k, dtok, ua, p_us[r],
                    &p_accs[r], &p_samps[r], &p_lses[r], &p_pds[r]
                );
                p_oks[r] = rok;
                if (!rok || (r < n && !p_accs[r])) {
                    int32_t prev = p_stop->load(std::memory_order_relaxed);
                    while (r < prev && !p_stop->compare_exchange_weak(prev, r, std::memory_order_relaxed)) {}
                }
            });
            ok = 1;
            int32_t m_found = -1;
            for (int32_t r = 1; r < n; ++r) {
                if (!oks[r]) { out_m = r; ok = 2; m_found = r; break; }
                out_lses[r] = lses[r];
                out_pds[r] = pds[r];
                if (!accs[r]) { out_m = r; out_final = samps[r]; m_found = r; break; }
            }
            if (ok == 1 && m_found < 0) {
                if (!oks[n]) { out_m = n; ok = 2; }
                else {
                    out_lses[n] = lses[n];
                    out_pds[n] = pds[n];
                    out_m = n;
                    out_final = samps[n];
                }
            }
        }
    }
    Py_END_ALLOW_THREADS
    view_guard.release();

    if (ok == 0) Py_RETURN_NONE;
    if (ok == 2) {
        // Exact prefix rows [0..out_m-1] accepted on CPU; caller MUST run GPU _accept ONLY on [out_m:]!
        if (!return_pds) return Py_BuildValue("(iOO)", out_m, Py_None, Py_None);
        return Py_BuildValue("(iOOO)", out_m, Py_None, Py_None, Py_None);
    }
    int32_t cnt = out_m + 1;
    PyRef lse_list(PyList_New(cnt));
    if (!lse_list) return nullptr;
    for (int32_t i = 0; i < cnt; ++i) {
        PyObject* f = PyFloat_FromDouble(static_cast<double>(out_lses[i]));
        if (!f) return nullptr;
        PyList_SET_ITEM(lse_list.p, i, f);
    }
    if (!return_pds) {
        return Py_BuildValue("(iiO)", out_m, out_final, lse_list.p);
    }
    PyRef pd_list(PyList_New(cnt));
    if (!pd_list) return nullptr;
    for (int32_t i = 0; i < cnt; ++i) {
        PyObject* f = PyFloat_FromDouble(static_cast<double>(out_pds[i]));
        if (!f) return nullptr;
        PyList_SET_ITEM(pd_list.p, i, f);
    }
    return Py_BuildValue("(iiOO)", out_m, out_final, lse_list.p, pd_list.p);
}

// =========================================================================
// 4. Native C++ KVTail struct (zero Python __slots__ overhead!)
// =========================================================================

struct KVTailObj {
    PyObject_HEAD
    Py_ssize_t base_len;
    Py_ssize_t length;
    int compact_idx;
    PyObject* kv_k;
    PyObject* kv_v;
    PyObject* idx_k;
    PyObject* idx_v;
    PyObject* kv_cache;
    PyObject* idx_cache;
    Py_ssize_t cached_bl;
    PyObject* py_base_len;
    PyObject* py_base_blocks;
};

static int kvtail_traverse(KVTailObj* self, visitproc visit, void* arg) {
    Py_VISIT(self->kv_k);
    Py_VISIT(self->kv_v);
    Py_VISIT(self->idx_k);
    Py_VISIT(self->idx_v);
    Py_VISIT(self->kv_cache);
    Py_VISIT(self->idx_cache);
    Py_VISIT(self->py_base_len);
    Py_VISIT(self->py_base_blocks);
    return 0;
}

static int kvtail_clear(KVTailObj* self) {
    Py_CLEAR(self->kv_k);
    Py_CLEAR(self->kv_v);
    Py_CLEAR(self->idx_k);
    Py_CLEAR(self->idx_v);
    Py_CLEAR(self->kv_cache);
    Py_CLEAR(self->idx_cache);
    Py_CLEAR(self->py_base_len);
    Py_CLEAR(self->py_base_blocks);
    self->cached_bl = -1;
    return 0;
}

static void kvtail_dealloc(KVTailObj* self) {
    PyObject_GC_UnTrack(self);
    kvtail_clear(self);
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static int kvtail_init(KVTailObj* self, PyObject* args, PyObject* /*kwds*/) {
    Py_ssize_t bl, len;
    PyObject *kk, *kv, *ik, *iv, *kc, *ic;
    int compact_idx = 0;
    if (!PyArg_ParseTuple(args, "nnOOOOOO|i", &bl, &len, &kk, &kv, &ik, &iv, &kc, &ic, &compact_idx)) return -1;
    self->base_len = bl;
    self->length = len;
    self->compact_idx = compact_idx ? 1 : 0;
    Py_XSETREF(self->kv_k, Py_XNewRef(kk));
    Py_XSETREF(self->kv_v, Py_XNewRef(kv));
    Py_XSETREF(self->idx_k, Py_XNewRef(ik));
    Py_XSETREF(self->idx_v, Py_XNewRef(iv));
    Py_XSETREF(self->kv_cache, Py_XNewRef(kc));
    Py_XSETREF(self->idx_cache, Py_XNewRef(ic));
    self->cached_bl = -1;
    Py_CLEAR(self->py_base_len);
    Py_CLEAR(self->py_base_blocks);
    return 0;
}

static PyMemberDef kvtail_members[] = {
    {"base_len", T_PYSSIZET, offsetof(KVTailObj, base_len), 0, nullptr},
    {"length", T_PYSSIZET, offsetof(KVTailObj, length), 0, nullptr},
    {"compact_idx", T_INT, offsetof(KVTailObj, compact_idx), 0, nullptr},
    {"kv_k", T_OBJECT_EX, offsetof(KVTailObj, kv_k), READONLY, nullptr},
    {"kv_v", T_OBJECT_EX, offsetof(KVTailObj, kv_v), READONLY, nullptr},
    {"idx_k", T_OBJECT_EX, offsetof(KVTailObj, idx_k), READONLY, nullptr},
    {"idx_v", T_OBJECT_EX, offsetof(KVTailObj, idx_v), READONLY, nullptr},
    {"kv_cache", T_OBJECT_EX, offsetof(KVTailObj, kv_cache), READONLY, nullptr},
    {"idx_cache", T_OBJECT_EX, offsetof(KVTailObj, idx_cache), READONLY, nullptr},
    {nullptr, 0, 0, 0, nullptr},
};

static PyObject* kvtail_reduce(KVTailObj* self, PyObject* /*args*/) {
    return Py_BuildValue(
        "(O(nnOOOOOOi))",
        reinterpret_cast<PyObject*>(Py_TYPE(self)),
        self->base_len, self->length,
        self->kv_k ? self->kv_k : Py_None,
        self->kv_v ? self->kv_v : Py_None,
        self->idx_k ? self->idx_k : Py_None,
        self->idx_v ? self->idx_v : Py_None,
        self->kv_cache ? self->kv_cache : Py_None,
        self->idx_cache ? self->idx_cache : Py_None,
        self->compact_idx
    );
}

static PyMethodDef kvtail_methods[] = {
    {"__reduce__", reinterpret_cast<PyCFunction>(kvtail_reduce), METH_NOARGS, "Pickle/deepcopy support."},
    {nullptr, nullptr, 0, nullptr},
};

static PyTypeObject KVTailType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "_qwen4_native.KVTail",
    .tp_basicsize = sizeof(KVTailObj),
    .tp_dealloc = reinterpret_cast<destructor>(kvtail_dealloc),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_doc = "Native C struct for Zero-CoW immutable-base KV/indexer tail buffer.",
    .tp_traverse = reinterpret_cast<traverseproc>(kvtail_traverse),
    .tp_clear = reinterpret_cast<inquiry>(kvtail_clear),
    .tp_methods = kvtail_methods,
    .tp_members = kvtail_members,
    .tp_init = reinterpret_cast<initproc>(kvtail_init),
    .tp_new = PyType_GenericNew,
};

// =========================================================================
// 5. Native C++ DecodeRunner — L1-resident 40-layer S=1 decode orchestrator
//    Eliminates ~589 Python calls, 132 getattr, 82 Module.__getattr__, and
//    197 Cache.__getitem__/__setitem__ calls per token via flat C++ slots
//    and direct PyObject_Vectorcall!
// =========================================================================

struct LayerSlot {
    bool is_linear;
    bool has_ple;
    bool sparse_attention;
    int R;
    int block_topk;
    int token_budget;
    PyObject* py_R;
    PyObject* py_block_topk;
    // DeltaNet compiled step
    PyObject* fast2;
    PyObject* dn_ss;
    // Attention compiled steps
    PyObject* pre_attn;
    PyObject* pre_att_ss;
    PyObject* pool_block;
    PyObject* post_attn;
    // PLE fast / fallback
    PyObject* ple_embed_kv;
    PyObject* ple_tail;
    PyObject* ple_tail_noinj;
    PyObject* ple_module;
    // Batch/verify compiled steps (v9)
    PyObject* cb_dn_inj;
    PyObject* cb_dn_noinj;
    PyObject* cb_dn_inj_cap;
    PyObject* cb_dn_noinj_cap;
    PyObject* cb_dn_inj_all;
    PyObject* cb_dn_noinj_all;
    PyObject* cb_att_step;
    PyObject* py_conv_dim;
    PyObject* py_conv_k;
};

struct DecodeRunnerObj {
    PyObject_HEAD
    int n_layers;
    int first_attention;
    int hc;
    int tail_min_ctx;
    int tail_cap;
    bool use_kv_tail;
    int n_ple;
    int* ple_layers;
    LayerSlot* slots;
    // Owned global callables & constants
    PyObject* embed_tokens;
    PyObject* tile_fn;
    PyObject* tile_reps;
    PyObject* final_fast;
    PyObject* final_s1_ss;
    PyObject* final_s1_noinj;
    PyObject* hc_mixer;
    PyObject* zx;
    PyObject* zi;
    PyObject* mx_array;
    PyObject* mx_int32;
    PyObject* mx_depends;
    PyObject* qsa_topk;
    PyObject* indexed_flash_decode;
    PyObject* qsa_topk_paged;
    PyObject* indexed_flash_decode_paged;
    PyObject* flush_all_tails;
    PyObject* ensure_tail;
    PyObject* l_inject;
};

static int runner_traverse(DecodeRunnerObj* self, visitproc visit, void* arg) {
    if (self->slots) {
        for (int i = 0; i < self->n_layers; ++i) {
            auto& s = self->slots[i];
            Py_VISIT(s.py_R); Py_VISIT(s.py_block_topk);
            Py_VISIT(s.fast2); Py_VISIT(s.dn_ss);
            Py_VISIT(s.pre_attn); Py_VISIT(s.pre_att_ss); Py_VISIT(s.pool_block); Py_VISIT(s.post_attn);
            Py_VISIT(s.ple_embed_kv); Py_VISIT(s.ple_tail); Py_VISIT(s.ple_tail_noinj); Py_VISIT(s.ple_module);
            Py_VISIT(s.cb_dn_inj); Py_VISIT(s.cb_dn_noinj);
            Py_VISIT(s.cb_dn_inj_cap); Py_VISIT(s.cb_dn_noinj_cap);
            Py_VISIT(s.cb_dn_inj_all); Py_VISIT(s.cb_dn_noinj_all);
            Py_VISIT(s.cb_att_step); Py_VISIT(s.py_conv_dim); Py_VISIT(s.py_conv_k);
        }
    }
    Py_VISIT(self->embed_tokens); Py_VISIT(self->tile_fn); Py_VISIT(self->tile_reps);
    Py_VISIT(self->final_fast); Py_VISIT(self->final_s1_ss); Py_VISIT(self->final_s1_noinj);
    Py_VISIT(self->hc_mixer); Py_VISIT(self->zx); Py_VISIT(self->zi);
    Py_VISIT(self->mx_array); Py_VISIT(self->mx_int32); Py_VISIT(self->mx_depends);
    Py_VISIT(self->qsa_topk); Py_VISIT(self->indexed_flash_decode);
    Py_VISIT(self->qsa_topk_paged); Py_VISIT(self->indexed_flash_decode_paged);
    Py_VISIT(self->flush_all_tails); Py_VISIT(self->ensure_tail); Py_VISIT(self->l_inject);
    return 0;
}

static int runner_clear(DecodeRunnerObj* self) {
    if (self->slots) {
        LayerSlot* old_slots = self->slots;
        int nl = self->n_layers;
        self->slots = nullptr;
        self->n_layers = 0;
        for (int i = 0; i < nl; ++i) {
            auto& s = old_slots[i];
            Py_XDECREF(s.py_R); Py_XDECREF(s.py_block_topk);
            Py_XDECREF(s.fast2); Py_XDECREF(s.dn_ss);
            Py_XDECREF(s.pre_attn); Py_XDECREF(s.pre_att_ss); Py_XDECREF(s.pool_block); Py_XDECREF(s.post_attn);
            Py_XDECREF(s.ple_embed_kv); Py_XDECREF(s.ple_tail); Py_XDECREF(s.ple_tail_noinj); Py_XDECREF(s.ple_module);
            Py_XDECREF(s.cb_dn_inj); Py_XDECREF(s.cb_dn_noinj);
            Py_XDECREF(s.cb_dn_inj_cap); Py_XDECREF(s.cb_dn_noinj_cap);
            Py_XDECREF(s.cb_dn_inj_all); Py_XDECREF(s.cb_dn_noinj_all);
            Py_XDECREF(s.cb_att_step); Py_XDECREF(s.py_conv_dim); Py_XDECREF(s.py_conv_k);
        }
        std::free(old_slots);
    } else {
        self->n_layers = 0;
    }
    if (self->ple_layers) {
        std::free(self->ple_layers);
        self->ple_layers = nullptr;
    }
    self->n_ple = 0;
    Py_CLEAR(self->embed_tokens); Py_CLEAR(self->tile_fn); Py_CLEAR(self->tile_reps);
    Py_CLEAR(self->final_fast); Py_CLEAR(self->final_s1_ss); Py_CLEAR(self->final_s1_noinj);
    Py_CLEAR(self->hc_mixer); Py_CLEAR(self->zx); Py_CLEAR(self->zi);
    Py_CLEAR(self->mx_array); Py_CLEAR(self->mx_int32); Py_CLEAR(self->mx_depends);
    Py_CLEAR(self->qsa_topk); Py_CLEAR(self->indexed_flash_decode);
    Py_CLEAR(self->qsa_topk_paged); Py_CLEAR(self->indexed_flash_decode_paged);
    Py_CLEAR(self->flush_all_tails); Py_CLEAR(self->ensure_tail); Py_CLEAR(self->l_inject);
    return 0;
}

static void runner_dealloc(DecodeRunnerObj* self) {
    PyObject_GC_UnTrack(self);
    runner_clear(self);
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static inline bool tuple_n(PyObject* o, Py_ssize_t n, const char* what) {
    if (PyTuple_CheckExact(o) && PyTuple_GET_SIZE(o) >= n) return true;
    PyErr_Format(PyExc_TypeError, "%s must return a tuple of >= %zd items", what, n);
    return false;
}

static inline bool list_n(PyObject* o, Py_ssize_t n, const char* what) {
    if (PyList_CheckExact(o) && PyList_GET_SIZE(o) >= n) return true;
    PyErr_Format(PyExc_TypeError, "%s must be a list of >= %zd items", what, n);
    return false;
}

static inline PyObject* get_opt_attr_ref(PyObject* obj, PyObject* name) {
    if (!obj || obj == Py_None) return nullptr;
    PyObject* v = PyObject_GetAttr(obj, name);
    if (!v) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError)) PyErr_Clear();
        return nullptr;
    }
    if (v == Py_None) {
        Py_DECREF(v);
        return nullptr;
    }
    return v;
}

static int runner_init(DecodeRunnerObj* self, PyObject* args, PyObject* /*kwds*/) {
    PyObject *slots_seq, *globals_dict;
    int first_attn, hc, tail_min_ctx, tail_cap, use_kv_tail;
    if (!PyArg_ParseTuple(args, "OOiiiii", &slots_seq, &globals_dict,
                          &first_attn, &hc, &tail_min_ctx, &tail_cap, &use_kv_tail)) {
        return -1;
    }
    if (tail_cap < 1 || tail_cap > 256) {
        PyErr_SetString(PyExc_ValueError, "tail_cap must be in 1..256 (size of the cached slice table)");
        return -1;
    }
    if (!PyDict_Check(globals_dict)) {
        PyErr_SetString(PyExc_TypeError, "globals must be a dict");
        return -1;
    }
    if (self->slots) {
        PyErr_SetString(PyExc_RuntimeError, "DecodeRunner is already initialised");
        return -1;
    }
    PyRef fast_s(PySequence_Fast(slots_seq, "slots must be a sequence"));
    if (!fast_s) return -1;
    int nl = static_cast<int>(PySequence_Fast_GET_SIZE(fast_s.p));
    if (nl < 1 || first_attn < 0 || first_attn >= nl) {
        PyErr_SetString(PyExc_ValueError, "first_attention must index a slot");
        return -1;
    }
    self->n_layers = nl;
    self->first_attention = first_attn;
    self->hc = hc;
    self->tail_min_ctx = tail_min_ctx;
    self->tail_cap = tail_cap;
    self->use_kv_tail = (use_kv_tail != 0);
    self->slots = static_cast<LayerSlot*>(std::calloc(static_cast<size_t>(nl), sizeof(LayerSlot)));
    self->ple_layers = static_cast<int*>(std::calloc(static_cast<size_t>(nl > 0 ? nl : 1), sizeof(int)));
    self->n_ple = 0;
    if (!self->slots || !self->ple_layers) {
        runner_clear(self);
        PyErr_NoMemory();
        return -1;
    }

    auto get_dict_req = [&](const char* key) -> PyObject* {
        PyObject* v = PyDict_GetItemString(globals_dict, key);
        if (!v) {
            if (!PyErr_Occurred()) PyErr_Format(PyExc_KeyError, "missing global '%s'", key);
            return nullptr;
        }
        Py_INCREF(v);
        return v;
    };
    if (!(self->embed_tokens = get_dict_req("embed_tokens")) ||
        !(self->tile_fn = get_dict_req("tile_fn")) ||
        !(self->tile_reps = Py_BuildValue("(iii)", 1, 1, hc)) ||
        !(self->final_fast = get_dict_req("final_fast"))) {
        runner_clear(self);
        return -1;
    }
    {
        PyObject* hm = PyDict_GetItemString(globals_dict, "hc_mixer");
        if (hm && hm != Py_None) { Py_INCREF(hm); self->hc_mixer = hm; }
        auto get_dict_opt_any = [&](std::initializer_list<const char*> keys) -> PyObject* {
            for (const char* k : keys) {
                PyObject* v = PyDict_GetItemString(globals_dict, k);
                if (v && v != Py_None) { Py_INCREF(v); return v; }
            }
            return nullptr;
        };
        PyObject* inner_obj = PyDict_GetItemString(globals_dict, "inner");
        self->final_s1_ss = get_dict_opt_any({"final_ss", "final_s1_ss", "final_fast_ss", "_final_ss"});
        if (!self->final_s1_ss && inner_obj) {
            self->final_s1_ss = get_opt_attr_ref(inner_obj, G.s__final_ss);
            if (PyErr_Occurred()) { runner_clear(self); return -1; }
        }
        self->final_s1_noinj = get_dict_opt_any({"final_noinj", "final_s1_noinj", "final_fast_noinj", "_final_noinj"});
        if (!self->final_s1_noinj && inner_obj) {
            self->final_s1_noinj = get_opt_attr_ref(inner_obj, G.s__final_noinj);
            if (PyErr_Occurred()) { runner_clear(self); return -1; }
        }
    }
    if (!(self->zx = get_dict_req("zx")) ||
        !(self->zi = get_dict_req("zi")) ||
        !(self->mx_array = get_dict_req("mx_array")) ||
        !(self->mx_int32 = get_dict_req("mx_int32")) ||
        !(self->mx_depends = get_dict_req("mx_depends")) ||
        !(self->qsa_topk = get_dict_req("qsa_topk")) ||
        !(self->indexed_flash_decode = get_dict_req("indexed_flash_decode"))) {
        runner_clear(self);
        return -1;
    }
    {
        PyObject* qp = PyDict_GetItemString(globals_dict, "qsa_topk_paged");
        if (qp && qp != Py_None) { Py_INCREF(qp); self->qsa_topk_paged = qp; }
        PyObject* fp = PyDict_GetItemString(globals_dict, "indexed_flash_decode_paged");
        if (fp && fp != Py_None) { Py_INCREF(fp); self->indexed_flash_decode_paged = fp; }
    }
    if (!(self->flush_all_tails = get_dict_req("flush_all_tails")) ||
        !(self->ensure_tail = get_dict_req("ensure_tail")) ||
        !(self->l_inject = get_dict_req("l_inject"))) {
        runner_clear(self);
        return -1;
    }

    PyObject** items = PySequence_Fast_ITEMS(fast_s.p);
    for (int i = 0; i < nl; ++i) {
        PyObject* d = items[i];
        if (!PyDict_Check(d)) {
            PyErr_Format(PyExc_TypeError, "slot %d must be a dict", i);
            runner_clear(self);
            return -1;
        }
        for (const char* key : {"is_linear", "has_ple", "sparse_attention", "R", "block_topk", "token_budget"}) {
            if (!PyDict_GetItemString(d, key)) {
                PyErr_Format(PyExc_KeyError, "slot %d lacks '%s'", i, key);
                runner_clear(self);
                return -1;
            }
        }
        auto& s = self->slots[i];
        if (!parse_bool_strict(PyDict_GetItemString(d, "is_linear"), s.is_linear) ||
            !parse_bool_strict(PyDict_GetItemString(d, "has_ple"), s.has_ple) ||
            !parse_bool_strict(PyDict_GetItemString(d, "sparse_attention"), s.sparse_attention) ||
            !parse_int_strict(PyDict_GetItemString(d, "R"), s.R) ||
            !parse_int_strict(PyDict_GetItemString(d, "block_topk"), s.block_topk) ||
            !parse_int_strict(PyDict_GetItemString(d, "token_budget"), s.token_budget) ||
            !(s.py_R = PyLong_FromLong(s.R)) ||
            !(s.py_block_topk = PyLong_FromLong(s.block_topk))) {
            runner_clear(self);
            return -1;
        }

        auto opt_ref = [&](const char* k) -> PyObject* {
            PyObject* v = PyDict_GetItemString(d, k);
            if (!v || v == Py_None) return nullptr;
            Py_INCREF(v);
            return v;
        };
        auto opt_ref_any = [&](std::initializer_list<const char*> keys) -> PyObject* {
            for (const char* k : keys) {
                PyObject* v = PyDict_GetItemString(d, k);
                if (v && v != Py_None) { Py_INCREF(v); return v; }
            }
            return nullptr;
        };
        PyObject* layer_obj = PyDict_GetItemString(d, "layer_obj");
        if (!layer_obj) layer_obj = PyDict_GetItemString(d, "layer");
        s.fast2 = opt_ref("fast2");
        if (s.is_linear) {
            s.dn_ss = opt_ref_any({"dn_ss", "fast2_ss", "_fast2_ss"});
            if (!s.dn_ss && layer_obj) {
                s.dn_ss = get_opt_attr_ref(layer_obj, G.s__fast2_ss);
                if (PyErr_Occurred()) { runner_clear(self); return -1; }
            }
        }
        s.pre_attn = opt_ref("pre_attn");
        if (!s.is_linear) {
            s.pre_att_ss = opt_ref_any({"pre_att_ss", "pre_attn_ss", "fast2_pre_ss", "_fast2_pre_ss"});
            if (!s.pre_att_ss && layer_obj) {
                s.pre_att_ss = get_opt_attr_ref(layer_obj, G.s__fast2_pre_ss);
                if (PyErr_Occurred()) { runner_clear(self); return -1; }
            }
        }
        s.pool_block = opt_ref("pool_block");
        s.post_attn = opt_ref("post_attn");
        s.ple_embed_kv = opt_ref("ple_embed_kv");
        s.ple_tail = opt_ref("ple_tail");
        s.ple_tail_noinj = opt_ref_any({"ple_tail_noinj", "_ple_tail_noinj"});
        s.ple_module = opt_ref("ple_module");
        s.cb_dn_inj = opt_ref("cb_dn_inj");
        s.cb_dn_noinj = opt_ref("cb_dn_noinj");
        s.cb_dn_inj_cap = opt_ref("cb_dn_inj_cap");
        s.cb_dn_noinj_cap = opt_ref("cb_dn_noinj_cap");
        s.cb_dn_inj_all = opt_ref("cb_dn_inj_all");
        s.cb_dn_noinj_all = opt_ref("cb_dn_noinj_all");
        s.cb_att_step = opt_ref("cb_att_step");
        s.py_conv_dim = opt_ref("conv_dim");
        s.py_conv_k = opt_ref("conv_k");
        if (s.has_ple && s.ple_embed_kv) {
            self->ple_layers[self->n_ple++] = i;
        }
        if (PyErr_Occurred()) { runner_clear(self); return -1; }
        if ((s.is_linear ? !s.fast2 : (!s.pre_attn || !s.pool_block || !s.post_attn || s.R < 1)) ||
            (s.has_ple && !s.ple_module) || (s.ple_embed_kv && !s.ple_tail)) {
            PyErr_Format(PyExc_ValueError, "slot %d lacks a required callable or has R < 1", i);
            runner_clear(self);
            return -1;
        }
    }
    return 0;
}

static inline bool has_non_none_attr(PyObject* obj, PyObject* name) {
    PyObject* v = PyObject_GetAttr(obj, name);
    if (!v) { PyErr_Clear(); return false; }
    bool res = (v != Py_None);
    Py_DECREF(v);
    return res;
}

static inline bool has_true_attr(PyObject* obj, PyObject* name) {
    PyObject* v = PyObject_GetAttr(obj, name);
    if (!v) { PyErr_Clear(); return false; }
    int rv = PyObject_IsTrue(v);
    Py_DECREF(v);
    if (rv < 0) { PyErr_Clear(); return false; }
    return rv == 1;
}

static inline bool has_any_attr(PyObject* obj, PyObject* name) {
    int r = PyObject_HasAttr(obj, name);
    return r > 0;
}

// CacheList.caches is a tuple after __init__ and a list after CacheList.from_state (load_prompt_cache)!
static inline bool seq_get2(PyObject* seq, PyObject** out0, PyObject** out1) {
    if (PyTuple_Check(seq)) {
        if (PyTuple_GET_SIZE(seq) < 2) return false;
        *out0 = PyTuple_GET_ITEM(seq, 0);
        *out1 = PyTuple_GET_ITEM(seq, 1);
        return true;
    }
    if (PyList_Check(seq)) {
        if (PyList_GET_SIZE(seq) < 2) return false;
        *out0 = PyList_GET_ITEM(seq, 0);
        *out1 = PyList_GET_ITEM(seq, 1);
        return true;
    }
    return false;
}

// Fast C-level decode_ready(cache) — replaces 40-layer Python getattr/hasattr loop!
static bool check_slot_ready(const LayerSlot& sl, PyObject* c) {
    if (sl.is_linear) {
        PyRef clist(PyObject_GetAttr(c, G.s_cache));
        if (!clist || !PyList_Check(clist.p) || PyList_GET_SIZE(clist.p) < 2) {
            PyErr_Clear(); return false;
        }
        if (PyList_GET_ITEM(clist.p, 1) == Py_None) return false;
        if (has_non_none_attr(c, G.s_lengths) || has_non_none_attr(c, G.s_left_padding)) return false;
    } else {
        PyRef ctup(PyObject_GetAttr(c, G.s_caches));
        PyObject *kv = nullptr, *idx = nullptr;
        if (!ctup || !seq_get2(ctup.p, &kv, &idx)) {
            PyErr_Clear(); return false;
        }
        if (has_non_none_attr(kv, G.s_left_padding) || has_any_attr(kv, G.s_bits) ||
            has_non_none_attr(idx, G.s_left_padding)) {
            return false;
        }
    }
    return true;
}

static bool check_decode_ready(DecodeRunnerObj* self, PyObject* cache_obj) {
    if (!self->slots || self->n_layers <= 0) return false;
    if (!PyList_Check(cache_obj) || PyList_GET_SIZE(cache_obj) != self->n_layers) return false;
    for (int i = 0; i < self->n_layers; ++i) {
        if (!check_slot_ready(self->slots[i], PyList_GET_ITEM(cache_obj, i))) return false;
    }
    return true;
}

static bool check_decode_ready_looped(DecodeRunnerObj* self, PyObject* cache_obj,
                                      int core_start, int core_end, int num_passes) {
    if (!self->slots || self->n_layers <= 0) return false;
    if (core_start < 0 || core_end <= core_start || core_end > self->n_layers || num_passes < 1) return false;
    int core_len = core_end - core_start;
    Py_ssize_t want_n = static_cast<Py_ssize_t>(self->n_layers + core_len * (num_passes - 1));
    if (!PyList_Check(cache_obj) || PyList_GET_SIZE(cache_obj) != want_n) return false;
    for (int i = 0; i < self->n_layers; ++i) {
        if (!check_slot_ready(self->slots[i], PyList_GET_ITEM(cache_obj, i))) return false;
    }
    for (int p = 1; p < num_passes; ++p) {
        int base_idx = self->n_layers + (p - 1) * core_len;
        for (int j = 0; j < core_len; ++j) {
            if (!check_slot_ready(self->slots[core_start + j], PyList_GET_ITEM(cache_obj, base_idx + j))) {
                return false;
            }
        }
    }
    return true;
}

static PyObject* runner_decode_ready(DecodeRunnerObj* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) { PyErr_SetString(PyExc_TypeError, "decode_ready(cache) takes 1 arg"); return nullptr; }
    if (check_decode_ready(self, args[0])) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

static PyObject* runner_decode_ready_looped(DecodeRunnerObj* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "decode_ready_looped(cache, core_start, core_end, num_passes) takes 4 args");
        return nullptr;
    }
    int cs = 0, ce = 0, np = 0;
    if (!parse_int_strict(args[1], cs) ||
        !parse_int_strict(args[2], ce) ||
        !parse_int_strict(args[3], np)) {
        return nullptr;
    }
    if (check_decode_ready_looped(self, args[0], cs, ce, np)) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

// Execute a single S=1 layer slot `li` against cache entry `c`, updating (h, px, pinj) in-place.
static bool run_s1_layer(
    DecodeRunnerObj* self, int li, PyObject* c, PyObject* ids,
    PyRef& h, PyRef& px, PyRef& pinj,
    const std::vector<PyRef>& ple_kv, const std::vector<PyRef>& ple_nc3,
    Py_ssize_t off, Py_ssize_t n_new, bool need_blk,
    PyObject* off_arr, PyObject* off_blk, bool tail_enabled, bool run_ple
) {
    const auto& sl = self->slots[li];

    if (run_ple && sl.has_ple) {
        if (ple_kv[li]) {
            PyRef clist(PyObject_GetAttr(c, G.s_cache));
            if (!clist || !list_n(clist.p, 4, "ArraysCache.cache")) return false;
            PyObject* c2 = PyList_GET_ITEM(clist.p, 2);
            PyRef pt_out;
            if (!pinj || !px) {
                // v16 defensive guard: h ALREADY contains post-inject hout!
                if (sl.ple_tail_noinj) {
                    PyObject* pt_args[3] = {h.p, ple_kv[li].p, c2};
                    pt_out.reset(PyObject_Vectorcall(sl.ple_tail_noinj, pt_args, 3, nullptr));
                } else {
                    PyObject* pt_args[5] = {h.p, self->zx, self->zi, ple_kv[li].p, c2};
                    pt_out.reset(PyObject_Vectorcall(sl.ple_tail, pt_args, 5, nullptr));
                }
            } else {
                PyObject* pt_args[5] = {h.p, px.p, pinj.p, ple_kv[li].p, c2};
                pt_out.reset(PyObject_Vectorcall(sl.ple_tail, pt_args, 5, nullptr));
            }
            if (!pt_out || !tuple_n(pt_out.p, 2, "ple_tail")) return false;
            h = PyRef::borrow(PyTuple_GET_ITEM(pt_out.p, 0));
            list_replace_item(clist.p, 2, PyTuple_GET_ITEM(pt_out.p, 1));
            list_replace_item(clist.p, 3, ple_nc3[li].p);
            px = PyRef::borrow(self->zx);
            pinj = PyRef::borrow(self->zi);
        } else {
            if (px && pinj && !(px.p == self->zx && pinj.p == self->zi)) {
                PyObject* ij_args[3] = {h.p, px.p, pinj.p};
                h.reset(PyObject_Vectorcall(self->l_inject, ij_args, 3, nullptr));
                if (!h) return false;
            }
            px = PyRef::borrow(self->zx);
            pinj = PyRef::borrow(self->zi);
            PyObject* pm_args[3] = {h.p, ids, c};
            PyRef ple_add(PyObject_Vectorcall(sl.ple_module, pm_args, 3, nullptr));
            if (!ple_add) return false;
            h.reset(PyNumber_Add(h.p, ple_add.p));
            if (!h) return false;
        }
    }

    if (sl.is_linear) {
        PyRef clist(PyObject_GetAttr(c, G.s_cache));
        if (!clist || !list_n(clist.p, 2, "ArraysCache.cache")) return false;
        PyRef out;
        if (!pinj && px && sl.dn_ss) {
            PyObject* f_args[4] = {
                h.p, px.p,
                PyList_GET_ITEM(clist.p, 0),
                PyList_GET_ITEM(clist.p, 1),
            };
            out.reset(PyObject_Vectorcall(sl.dn_ss, f_args, 4, nullptr));
        } else {
            if (!pinj || !px) {
                px = PyRef::borrow(self->zx);
                pinj = PyRef::borrow(self->zi);
            }
            PyObject* f_args[5] = {
                h.p, px.p, pinj.p,
                PyList_GET_ITEM(clist.p, 0),
                PyList_GET_ITEM(clist.p, 1),
            };
            out.reset(PyObject_Vectorcall(sl.fast2, f_args, 5, nullptr));
        }
        if (!out || !tuple_n(out.p, 5, "fast2")) return false;
        h = PyRef::borrow(PyTuple_GET_ITEM(out.p, 0));
        PyObject* r1 = PyTuple_GET_ITEM(out.p, 1);
        PyObject* r2 = PyTuple_GET_ITEM(out.p, 2);
        px = (r1 == Py_None) ? PyRef() : PyRef::borrow(r1);
        pinj = (r2 == Py_None) ? PyRef() : PyRef::borrow(r2);
        list_replace_item(clist.p, 0, PyTuple_GET_ITEM(out.p, 3));
        list_replace_item(clist.p, 1, PyTuple_GET_ITEM(out.p, 4));
        return true;
    }

    PyRef ctup(PyObject_GetAttr(c, G.s_caches));
    PyObject *kv_cache = nullptr, *idx_cache = nullptr;
    if (!ctup || !seq_get2(ctup.p, &kv_cache, &idx_cache)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "CacheList.caches must have >= 2 entries");
        return false;
    }

    PyRef pa_out;
    if (!pinj && px && sl.pre_att_ss) {
        PyObject* pa_args[3] = {h.p, px.p, off_arr};
        pa_out.reset(PyObject_Vectorcall(sl.pre_att_ss, pa_args, 3, nullptr));
    } else {
        if (!pinj || !px) {
            px = PyRef::borrow(self->zx);
            pinj = PyRef::borrow(self->zi);
        }
        PyObject* pa_args[4] = {h.p, px.p, pinj.p, off_arr};
        pa_out.reset(PyObject_Vectorcall(sl.pre_attn, pa_args, 4, nullptr));
    }
    if (!pa_out || !tuple_n(pa_out.p, 8, "pre_attn")) return false;
    h = PyRef::borrow(PyTuple_GET_ITEM(pa_out.p, 0));
    PyObject* inject = PyTuple_GET_ITEM(pa_out.p, 1);
    PyObject* q = PyTuple_GET_ITEM(pa_out.p, 2);
    PyObject* k = PyTuple_GET_ITEM(pa_out.p, 3);
    PyObject* v = PyTuple_GET_ITEM(pa_out.p, 4);
    PyObject* gate = PyTuple_GET_ITEM(pa_out.p, 5);
    PyObject* iq = PyTuple_GET_ITEM(pa_out.p, 6);
    PyObject* raw_k = PyTuple_GET_ITEM(pa_out.p, 7);

    bool c_is_paged = (self->qsa_topk_paged != nullptr &&
                       self->indexed_flash_decode_paged != nullptr &&
                       has_true_attr(c, G.s_is_live_paged));
    bool use_tail = (!c_is_paged) && tail_enabled && (off >= self->tail_min_ctx);

    PyRef gated;
    if (c_is_paged) {
        PyObject* upd_attr = has_true_attr(kv_cache, G.s_is_q8_kv) ? G.s_update_q8 : G.s_update_and_fetch;
        PyRef kv_uf(PyObject_GetAttr(kv_cache, upd_attr));
        if (!kv_uf) return false;
        PyObject* kv_a[2] = {k, v};
        PyRef r1(PyObject_Vectorcall(kv_uf.p, kv_a, 2, nullptr));
        if (!r1) return false;

        PyRef step_fn(PyObject_GetAttr(idx_cache, G.s_step_s1));
        if (!step_fn) return false;
        PyObject* st_a[3] = {raw_k, sl.pool_block, need_blk ? off_blk : Py_None};
        PyRef r2(PyObject_Vectorcall(step_fn.p, st_a, 3, nullptr));
        if (!r2) return false;

        PyRef arena(PyObject_GetAttr(c, G.s_arena));
        if (!arena) return false;
        PyRef pt(PyObject_GetAttr(c, G.s_page_table));
        if (!pt) return false;
        PyRef base_len_py(PyObject_GetAttr(c, G.s_base_len));
        if (!base_len_py) return false;
        PyRef base_blks_py(PyObject_GetAttr(c, G.s_base_blocks));
        if (!base_blks_py) return false;
        PyRef kv_len_py(PyObject_GetAttr(c, G.s_offset));
        if (!kv_len_py) return false;
        PyRef ak(PyObject_GetAttr(arena.p, G.s_arena_k));
        if (!ak) return false;
        PyRef av(PyObject_GetAttr(arena.p, G.s_arena_v));
        if (!av) return false;
        PyRef aidx(PyObject_GetAttr(arena.p, G.s_arena_idx));
        if (!aidx) return false;
        PyRef t_k(PyObject_GetAttr(kv_cache, G.s_keys));
        if (!t_k) return false;
        PyRef t_v(PyObject_GetAttr(kv_cache, G.s_values));
        if (!t_v) return false;
        PyRef t_iv(PyObject_GetAttr(idx_cache, G.s_values));
        if (!t_iv) return false;

        Py_ssize_t kv_len = 0;
        if (!parse_ssize_strict(kv_len_py.p, kv_len)) return false;
        if (!sl.sparse_attention || kv_len <= sl.token_budget) {
            PyErr_SetString(PyExc_RuntimeError, "LivePagedCacheList requires sparse_attention and kv_len > token_budget");
            return false;
        }
        PyRef nb_py(PyLong_FromSsize_t(kv_len / sl.R));
        if (!nb_py) return false;
        PyObject* top_args[7] = {iq, aidx.p, pt.p, nb_py.p, base_blks_py.p, t_iv.p, sl.py_block_topk};
        PyRef top(PyObject_Vectorcall(self->qsa_topk_paged, top_args, 7, nullptr));
        if (!top) return false;

        PyObject* fl_args[11] = {q, ak.p, av.p, pt.p, gate, top.p, kv_len_py.p,
                                 base_len_py.p, t_k.p, t_v.p, sl.py_R};
        gated.reset(PyObject_Vectorcall(self->indexed_flash_decode_paged, fl_args, 11, nullptr));
        if (!gated) return false;
    } else if (use_tail && sl.sparse_attention) {
        PyRef tail_ref(PyObject_GetAttr(c, G.s_kv_tail));
        if (!tail_ref) PyErr_Clear();
        KVTailObj* tail = nullptr;
        if (tail_ref && Py_IS_TYPE(tail_ref.p, &KVTailType)) {
            auto* cand = reinterpret_cast<KVTailObj*>(tail_ref.p);
            if (cand->kv_cache == kv_cache &&
                off == cand->base_len + cand->length &&
                cand->length >= 0 &&
                cand->length < self->tail_cap) {
                tail = cand;
            }
        }
        if (!tail) {
            PyObject* et_args[4] = {c, kv_cache, idx_cache, sl.py_R};
            tail_ref.reset(PyObject_Vectorcall(self->ensure_tail, et_args, 4, nullptr));
            if (!tail_ref) return false;
            if (!Py_IS_TYPE(tail_ref.p, &KVTailType)) {
                PyErr_SetString(PyExc_TypeError, "_ensure_tail must return _qwen4_native.KVTail");
                return false;
            }
            tail = reinterpret_cast<KVTailObj*>(tail_ref.p);
        }
        if (!tail->kv_k || !tail->kv_v || !tail->idx_k || !tail->idx_v ||
            !tail->kv_cache || !tail->idx_cache) {
            PyErr_SetString(PyExc_RuntimeError, "KVTail is not initialised");
            return false;
        }
        Py_ssize_t pos = tail->length;
        if (pos < 0 || pos >= self->tail_cap || (need_blk && pos < 3)) {
            PyErr_SetString(PyExc_RuntimeError, "KVTail length out of range");
            return false;
        }
        PyObject* sl1 = G.slice_1[pos];
        if (PyObject_SetItem(tail->kv_k, sl1, k) < 0) return false;
        if (PyObject_SetItem(tail->kv_v, sl1, v) < 0) return false;
        if (PyObject_SetItem(tail->idx_k, sl1, raw_k) < 0) return false;

        if (need_blk) {
            PyRef w4(PyObject_GetItem(tail->idx_k, G.slice_4[pos]));
            if (!w4) return false;
            PyObject* pb_args[2] = {w4.p, off_blk};
            PyRef pb(PyObject_Vectorcall(sl.pool_block, pb_args, 2, nullptr));
            if (!pb) return false;
            PyObject* iv_sl = tail->compact_idx ? G.slice_1[pos / sl.R] : sl1;
            if (PyObject_SetItem(tail->idx_v, iv_sl, pb.p) < 0) return false;
        }

        Py_ssize_t kv_len = tail->base_len + pos + 1;
        PyRef kv_len_py(PyLong_FromSsize_t(kv_len));
        if (!kv_len_py) return false;
        if (PyObject_SetAttr(kv_cache, G.s_offset, kv_len_py.p) < 0) return false;
        if (PyObject_SetAttr(idx_cache, G.s_offset, kv_len_py.p) < 0) {
            PyObject *et = nullptr, *ev = nullptr, *etb = nullptr;
            PyErr_Fetch(&et, &ev, &etb);
            PyRef old_off(PyLong_FromSsize_t(tail->base_len + pos));
            if (old_off) {
                if (PyObject_SetAttr(kv_cache, G.s_offset, old_off.p) < 0) PyErr_Clear();
            } else {
                PyErr_Clear();
            }
            PyErr_Restore(et, ev, etb);
            return false;
        }
        tail->length = pos + 1;

        PyRef idx_vals(PyObject_GetAttr(idx_cache, G.s_values));
        if (!idx_vals) return false;
        PyRef kv_keys(PyObject_GetAttr(kv_cache, G.s_keys));
        if (!kv_keys) return false;
        PyRef kv_vals(PyObject_GetAttr(kv_cache, G.s_values));
        if (!kv_vals) return false;

        PyRef nb_py(PyLong_FromSsize_t(kv_len / sl.R));
        if (!nb_py) return false;
        if (tail->cached_bl != tail->base_len || !tail->py_base_len || !tail->py_base_blocks) {
            PyRef pbl(PyLong_FromSsize_t(tail->base_len));
            if (!pbl) return false;
            PyRef pbb(PyLong_FromSsize_t(tail->base_len / sl.R));
            if (!pbb) return false;
            Py_XSETREF(tail->py_base_len, pbl.release());
            Py_XSETREF(tail->py_base_blocks, pbb.release());
            tail->cached_bl = tail->base_len;
        }
        PyObject* stride_py = tail->compact_idx ? G.py_one : sl.py_R;
        PyObject* top_args[8] = {iq, idx_vals.p, nb_py.p, sl.py_block_topk, sl.py_R,
                                 tail->idx_v, tail->py_base_blocks, stride_py};
        PyRef top(PyObject_Vectorcall(self->qsa_topk, top_args, 5, G.kwnames_qsa_tail_s));
        if (!top) return false;

        PyObject* fl_args[10] = {q, kv_keys.p, kv_vals.p, gate, top.p, kv_len_py.p, sl.py_R,
                                 tail->kv_k, tail->kv_v, tail->py_base_len};
        gated.reset(PyObject_Vectorcall(self->indexed_flash_decode, fl_args, 7, G.kwnames_flash));
        if (!gated) return false;
    } else {
        PyObject* upd_attr = has_true_attr(kv_cache, G.s_is_q8_kv) ? G.s_update_q8 : G.s_update_and_fetch;
        PyRef kv_uf(PyObject_GetAttr(kv_cache, upd_attr));
        if (!kv_uf) return false;
        PyObject* kv_a[2] = {k, v};
        PyRef r1(PyObject_Vectorcall(kv_uf.p, kv_a, 2, nullptr));
        if (!r1) return false;

        bool is_compact = has_any_attr(idx_cache, G.s_compact_idx);
        if (is_compact) {
            PyRef step_fn(PyObject_GetAttr(idx_cache, G.s_step_s1));
            if (!step_fn) return false;
            PyObject* st_a[3] = {raw_k, sl.pool_block, need_blk ? off_blk : Py_None};
            PyRef r2(PyObject_Vectorcall(step_fn.p, st_a, 3, nullptr));
            if (!r2) return false;
        } else {
            PyRef ix_uf(PyObject_GetAttr(idx_cache, G.s_update_and_fetch));
            if (!ix_uf) return false;
            PyObject* ix_a[2] = {raw_k, raw_k};
            PyRef r2(PyObject_Vectorcall(ix_uf.p, ix_a, 2, nullptr));
            if (!r2) return false;
        }

        PyRef idx_keys(PyObject_GetAttr(idx_cache, G.s_keys));
        if (!idx_keys) return false;
        PyRef idx_vals(PyObject_GetAttr(idx_cache, G.s_values));
        if (!idx_vals) return false;
        PyRef kv_keys(PyObject_GetAttr(kv_cache, G.s_keys));
        if (!kv_keys) return false;
        PyRef kv_vals(PyObject_GetAttr(kv_cache, G.s_values));
        if (!kv_vals) return false;

        if (!is_compact && need_blk) {
            PyRef a4(PyLong_FromSsize_t(n_new - 4));
            if (!a4) return false;
            PyRef b4(PyLong_FromSsize_t(n_new));
            if (!b4) return false;
            PyRef a1(PyLong_FromSsize_t(n_new - 1));
            if (!a1) return false;
            PyRef sall(PySlice_New(Py_None, Py_None, Py_None));
            if (!sall) return false;
            PyRef sl4(PySlice_New(a4.p, b4.p, Py_None));
            if (!sl4) return false;
            PyRef sl1(PySlice_New(a1.p, b4.p, Py_None));
            if (!sl1) return false;
            PyRef tup4(PyTuple_Pack(3, Py_Ellipsis, sl4.p, sall.p));
            if (!tup4) return false;
            PyRef tup1(PyTuple_Pack(3, Py_Ellipsis, sl1.p, sall.p));
            if (!tup1) return false;
            PyRef w4(PyObject_GetItem(idx_keys.p, tup4.p));
            if (!w4) return false;
            PyObject* pb_args[2] = {w4.p, off_blk};
            PyRef pb(PyObject_Vectorcall(sl.pool_block, pb_args, 2, nullptr));
            if (!pb) return false;
            if (PyObject_SetItem(idx_vals.p, tup1.p, pb.p) < 0) return false;
        }

        Py_ssize_t kv_len = n_new;
        PyRef kv_len_py(PyLong_FromSsize_t(kv_len));
        if (!kv_len_py) return false;
        if (kv_len > sl.token_budget && sl.sparse_attention) {
            PyRef nb_py(PyLong_FromSsize_t(kv_len / sl.R));
            if (!nb_py) return false;
            PyObject* stride_py = is_compact ? G.py_one : sl.py_R;
            PyObject* top_args[6] = {iq, idx_vals.p, nb_py.p, sl.py_block_topk, sl.py_R, stride_py};
            PyRef top(PyObject_Vectorcall(self->qsa_topk, top_args, 5, G.kwnames_qsa_s));
            if (!top) return false;
            PyObject* fl_args[7] = {q, kv_keys.p, kv_vals.p, gate, top.p, kv_len_py.p, sl.py_R};
            gated.reset(PyObject_Vectorcall(self->indexed_flash_decode, fl_args, 7, nullptr));
            if (!gated) return false;
        } else {
            PyRef deps(idx_vals.p != Py_None
                       ? PyTuple_Pack(2, idx_keys.p, idx_vals.p)
                       : PyTuple_Pack(1, idx_keys.p));
            if (!deps) return false;
            PyObject* dep_args[2] = {kv_keys.p, deps.p};
            kv_keys.reset(PyObject_Vectorcall(self->mx_depends, dep_args, 2, nullptr));
            if (!kv_keys) return false;
            if (PyObject_SetAttr(kv_cache, G.s_keys, kv_keys.p) < 0) return false;
            PyObject* fl_args[7] = {q, kv_keys.p, kv_vals.p, gate, Py_None, kv_len_py.p, sl.py_R};
            gated.reset(PyObject_Vectorcall(self->indexed_flash_decode, fl_args, 7, nullptr));
            if (!gated) return false;
        }
    }

    PyObject* po_args[3] = {h.p, gated.p, inject};
    PyRef po_out(PyObject_Vectorcall(sl.post_attn, po_args, 3, nullptr));
    if (!po_out || !tuple_n(po_out.p, 3, "post_attn")) return false;
    h = PyRef::borrow(PyTuple_GET_ITEM(po_out.p, 0));
    PyObject* r1 = PyTuple_GET_ITEM(po_out.p, 1);
    PyObject* r2 = PyTuple_GET_ITEM(po_out.p, 2);
    px = (r1 == Py_None) ? PyRef() : PyRef::borrow(r1);
    pinj = (r2 == Py_None) ? PyRef() : PyRef::borrow(r2);
    return true;
}

static inline bool flush_delayed_hc(DecodeRunnerObj* self, PyRef& h, PyRef& px, PyRef& pinj, bool reset_to_zeros) {
    if (px && pinj && !(px.p == self->zx && pinj.p == self->zi)) {
        PyObject* ij_args[3] = {h.p, px.p, pinj.p};
        h.reset(PyObject_Vectorcall(self->l_inject, ij_args, 3, nullptr));
        if (!h) return false;
    }
    if (reset_to_zeros) {
        px = PyRef::borrow(self->zx);
        pinj = PyRef::borrow(self->zi);
    } else {
        px.reset();
        pinj.reset();
    }
    return true;
}

// Execute a single S=2..64 verify layer slot `li` against cache entry `c`, updating (h, px, pinj) in-place.
static bool run_verify_layer(
    DecodeRunnerObj* self, int li, PyObject* c, PyObject* ids,
    PyRef& h, PyRef& px, PyRef& pinj,
    PyObject* off_arr, PyObject* S_py, PyObject* cap_dict, bool use_all, bool run_ple
) {
    const auto& sl = self->slots[li];

    if (run_ple && sl.has_ple) {
        if (!flush_delayed_hc(self, h, px, pinj, false)) return false;
        PyObject* pm_args[3] = {h.p, ids, c};
        PyRef ple_add(PyObject_Vectorcall(sl.ple_module, pm_args, 3, nullptr));
        if (!ple_add) return false;
        h.reset(PyNumber_Add(h.p, ple_add.p));
        if (!h) return false;
    }

    if (sl.is_linear) {
        PyRef clist(PyObject_GetAttr(c, G.s_cache));
        if (!clist || !list_n(clist.p, 2, "ArraysCache.cache")) return false;
        PyObject* cs = PyList_GET_ITEM(clist.p, 0);
        PyObject* ss = PyList_GET_ITEM(clist.p, 1);
        PyRef cs_hold, ss_hold;
        if (cap_dict) {
            cs_hold = PyRef::borrow(cs);
            ss_hold = PyRef::borrow(ss);
        }
        const bool has_inj = (px && pinj);
        PyObject* fn = nullptr;
        if (cap_dict) {
            if (use_all) fn = has_inj ? sl.cb_dn_inj_all : sl.cb_dn_noinj_all;
            else fn = has_inj ? sl.cb_dn_inj_cap : sl.cb_dn_noinj_cap;
        } else {
            fn = has_inj ? sl.cb_dn_inj : sl.cb_dn_noinj;
        }
        if (!fn) {
            PyErr_Format(PyExc_RuntimeError, "slot %d lacks cb_dn callable for verify_forward", li);
            return false;
        }
        PyRef out;
        if (has_inj) {
            PyObject* f_args[5] = {h.p, px.p, pinj.p, cs, ss};
            out.reset(PyObject_Vectorcall(fn, f_args, 5, nullptr));
        } else {
            PyObject* f_args[3] = {h.p, cs, ss};
            out.reset(PyObject_Vectorcall(fn, f_args, 3, nullptr));
        }
        if (!out) return false;
        Py_ssize_t want_n = cap_dict ? (use_all ? 7 : 11) : 5;
        if (!tuple_n(out.p, want_n, "cb_dn")) return false;
        h = PyRef::borrow(PyTuple_GET_ITEM(out.p, 0));
        {
            PyObject* r1 = PyTuple_GET_ITEM(out.p, 1);
            PyObject* r2 = PyTuple_GET_ITEM(out.p, 2);
            px = (r1 == Py_None) ? PyRef() : PyRef::borrow(r1);
            pinj = (r2 == Py_None) ? PyRef() : PyRef::borrow(r2);
        }
        list_replace_item(clist.p, 0, PyTuple_GET_ITEM(out.p, 3));
        list_replace_item(clist.p, 1, PyTuple_GET_ITEM(out.p, 4));
        if (cap_dict) {
            if (!sl.py_conv_dim || !sl.py_conv_k) {
                PyErr_Format(PyExc_RuntimeError, "slot %d lacks conv_dim/conv_k for cap_dict", li);
                return false;
            }
            PyRef key(PyLong_FromVoidPtr(c));
            if (!key) return false;
            PyRef rec;
            if (use_all) {
                rec.reset(PyTuple_Pack(
                    6, cs_hold.p, PyTuple_GET_ITEM(out.p, 5), sl.py_conv_dim,
                    sl.py_conv_k, ss_hold.p, PyTuple_GET_ITEM(out.p, 6)));
            } else {
                rec.reset(PyTuple_Pack(
                    10, cs_hold.p, PyTuple_GET_ITEM(out.p, 5), sl.py_conv_dim,
                    sl.py_conv_k, ss_hold.p,
                    PyTuple_GET_ITEM(out.p, 6), PyTuple_GET_ITEM(out.p, 7),
                    PyTuple_GET_ITEM(out.p, 8), PyTuple_GET_ITEM(out.p, 9),
                    PyTuple_GET_ITEM(out.p, 10)));
            }
            if (!rec || PyDict_SetItem(cap_dict, key.p, rec.p) < 0) return false;
        }
        return true;
    }

    if (!sl.cb_att_step) {
        PyErr_Format(PyExc_RuntimeError, "slot %d lacks cb_att_step callable for verify_forward", li);
        return false;
    }
    const bool has_inj = (px && pinj);
    PyObject* px_arg = has_inj ? px.p : Py_None;
    PyObject* pinj_arg = has_inj ? pinj.p : Py_None;
    PyObject* a_args[6] = {h.p, px_arg, pinj_arg, off_arr, c, S_py};
    PyRef a_out(PyObject_Vectorcall(sl.cb_att_step, a_args, 6, nullptr));
    if (!a_out || !tuple_n(a_out.p, 3, "cb_att_step")) return false;
    h = PyRef::borrow(PyTuple_GET_ITEM(a_out.p, 0));
    {
        PyObject* r1 = PyTuple_GET_ITEM(a_out.p, 1);
        PyObject* r2 = PyTuple_GET_ITEM(a_out.p, 2);
        px = (r1 == Py_None) ? PyRef() : PyRef::borrow(r1);
        pinj = (r2 == Py_None) ? PyRef() : PyRef::borrow(r2);
    }
    return true;
}

// Native C++ 40-layer S=1 forward pass:
//   runner.forward(ids, cache, capture_is_none[, use_kv_tail[, capture_hidden[, loop_spec]]])
// When loop_spec is omitted or None: runs exact 40-layer T=1 loop.
// When loop_spec is a 9-tuple:
//   (core_start, core_end, num_passes, mixer_mask_u64, mixer_is_post, mixer_uses_taps,
//    apply_entry_fn, apply_mixer_fn, apply_exit_fn)
static PyObject* runner_forward(DecodeRunnerObj* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 3 || nargs > 6) {
        PyErr_SetString(PyExc_TypeError, "forward(ids, cache, capture_is_none[, use_kv_tail[, capture_hidden[, loop_spec]]]) takes 3 to 6 args");
        return nullptr;
    }
    PyObject* ids = args[0];
    PyObject* cache = args[1];
    bool capture_none = false;
    if (!parse_bool_strict(args[2], capture_none)) return nullptr;
    bool tail_enabled = self->use_kv_tail;
    if (nargs >= 4 && !parse_bool_strict(args[3], tail_enabled)) return nullptr;
    bool capture_hidden = false;
    if (nargs >= 5 && !parse_bool_strict(args[4], capture_hidden)) return nullptr;
    PyObject* loop_spec = (nargs >= 6 && args[5] != Py_None) ? args[5] : nullptr;

    if (!self->slots || self->n_layers <= 0) {
        PyErr_SetString(PyExc_RuntimeError, "DecodeRunner is not initialised");
        return nullptr;
    }

    int core_start = 0, core_end = 0, num_passes = 1;
    uint64_t mixer_mask = 0;
    bool mixer_is_post = false, mixer_uses_taps = false;
    PyObject *apply_entry_fn = nullptr, *apply_mixer_fn = nullptr, *apply_exit_fn = nullptr;
    if (loop_spec) {
        if (!PyTuple_Check(loop_spec) || PyTuple_GET_SIZE(loop_spec) != 9) {
            PyErr_SetString(PyExc_TypeError, "loop_spec must be a 9-tuple");
            return nullptr;
        }
        if (!parse_int_strict(PyTuple_GET_ITEM(loop_spec, 0), core_start) ||
            !parse_int_strict(PyTuple_GET_ITEM(loop_spec, 1), core_end) ||
            !parse_int_strict(PyTuple_GET_ITEM(loop_spec, 2), num_passes) ||
            !parse_u64_strict(PyTuple_GET_ITEM(loop_spec, 3), mixer_mask) ||
            !parse_bool_strict(PyTuple_GET_ITEM(loop_spec, 4), mixer_is_post) ||
            !parse_bool_strict(PyTuple_GET_ITEM(loop_spec, 5), mixer_uses_taps)) {
            return nullptr;
        }
        apply_entry_fn = PyTuple_GET_ITEM(loop_spec, 6);
        apply_mixer_fn = PyTuple_GET_ITEM(loop_spec, 7);
        apply_exit_fn = PyTuple_GET_ITEM(loop_spec, 8);
        if (core_start < 0 || core_end <= core_start || core_end > self->n_layers || num_passes < 2) {
            PyErr_SetString(PyExc_ValueError, "invalid loop_spec geometry");
            return nullptr;
        }
        Py_ssize_t want_n = static_cast<Py_ssize_t>(self->n_layers + (core_end - core_start) * (num_passes - 1));
        if (!PyList_Check(cache) || PyList_GET_SIZE(cache) != want_n) {
            PyErr_Format(PyExc_ValueError, "looped cache must have length %zd", want_n);
            return nullptr;
        }
    } else {
        if (!PyList_Check(cache) || PyList_GET_SIZE(cache) != self->n_layers) {
            PyErr_SetString(PyExc_ValueError, "cache must be a list of length n_layers");
            return nullptr;
        }
    }

    // 1. Check first attention tail capacity & flush all tails in one batch if full
    PyRef fa_c_ref = PyRef::borrow(PyList_GET_ITEM(cache, self->first_attention));
    PyObject* fa_c = fa_c_ref.p;
    {
        PyRef fa_tail(PyObject_GetAttr(fa_c, G.s_kv_tail));
        if (!fa_tail) {
            PyErr_Clear();
        } else if (fa_tail.p != Py_None) {
            Py_ssize_t tlen = 0;
            if (Py_IS_TYPE(fa_tail.p, &KVTailType)) {
                tlen = reinterpret_cast<KVTailObj*>(fa_tail.p)->length;
            } else {
                PyRef tl(PyObject_GetAttr(fa_tail.p, G.s_length));
                if (!tl) return nullptr;
                if (!parse_ssize_strict(tl.p, tlen)) return nullptr;
            }
            if (tlen >= self->tail_cap) {
                PyObject* fa_args[1] = {cache};
                PyRef fl(PyObject_Vectorcall(self->flush_all_tails, fa_args, 1, nullptr));
                if (!fl) return nullptr;
            }
        }
    }

    // 2. Prefetch PLE n-gram lookups + kv_proj BEFORE Layer 0
    std::vector<PyRef> ple_kv(static_cast<size_t>(self->n_layers));
    std::vector<PyRef> ple_nc3(static_cast<size_t>(self->n_layers));
    if (capture_none && self->n_ple > 0) {
        const int ple_limit = loop_spec ? core_start : self->n_layers;
        for (int pi = 0; pi < self->n_ple; ++pi) {
            int li = self->ple_layers[pi];
            if (li >= ple_limit) continue;
            const auto& sl = self->slots[li];
            PyObject* c = PyList_GET_ITEM(cache, li);
            PyRef clist(PyObject_GetAttr(c, G.s_cache));
            if (!clist || !PyList_CheckExact(clist.p)) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "ArraysCache.cache must be a list");
                return nullptr;
            }
            if (PyList_GET_SIZE(clist.p) >= 4 &&
                PyList_GET_ITEM(clist.p, 2) != Py_None &&
                PyList_GET_ITEM(clist.p, 3) != Py_None) {
                PyObject* ek_args[2] = {ids, PyList_GET_ITEM(clist.p, 3)};
                PyRef ek_out(PyObject_Vectorcall(sl.ple_embed_kv, ek_args, 2, nullptr));
                if (!ek_out || !tuple_n(ek_out.p, 2, "ple_embed_kv")) return nullptr;
                ple_kv[li] = PyRef::borrow(PyTuple_GET_ITEM(ek_out.p, 0));
                ple_nc3[li] = PyRef::borrow(PyTuple_GET_ITEM(ek_out.p, 1));
            }
        }
    }

    // 3. Embed + tile(4)
    PyRef emb;
    {
        PyObject* e_args[1] = {ids};
        emb.reset(PyObject_Vectorcall(self->embed_tokens, e_args, 1, nullptr));
        if (!emb) return nullptr;
    }
    PyRef h;
    {
        PyObject* t_args[2] = {emb.p, self->tile_reps};
        h.reset(PyObject_Vectorcall(self->tile_fn, t_args, 2, nullptr));
        if (!h) return nullptr;
    }
    PyRef px = PyRef::borrow(self->zx);
    PyRef pinj = PyRef::borrow(self->zi);

    // 4. Shared attention offset scalars
    bool fa_is_paged = (self->qsa_topk_paged != nullptr &&
                        self->indexed_flash_decode_paged != nullptr &&
                        has_true_attr(fa_c, G.s_is_live_paged));
    Py_ssize_t off = 0;
    {
        if (fa_is_paged) {
            PyRef off_py(PyObject_GetAttr(fa_c, G.s_offset));
            if (!off_py) return nullptr;
            off = PyLong_AsSsize_t(off_py.p);
            if (off == -1 && PyErr_Occurred()) return nullptr;
        } else {
            PyRef fa_caches(PyObject_GetAttr(fa_c, G.s_caches));
            PyObject *kv0 = nullptr, *idx0 = nullptr;
            if (!fa_caches || !seq_get2(fa_caches.p, &kv0, &idx0)) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "CacheList.caches must have >= 2 entries");
                return nullptr;
            }
            PyRef off_py(PyObject_GetAttr(kv0, G.s_offset));
            if (!off_py) return nullptr;
            off = PyLong_AsSsize_t(off_py.p);
            if (off == -1 && PyErr_Occurred()) return nullptr;
        }
    }
    PyRef off_py(PyLong_FromSsize_t(off));
    if (!off_py) return nullptr;
    PyRef off_arr;
    {
        PyObject* a_args[2] = {off_py.p, self->mx_int32};
        off_arr.reset(PyObject_Vectorcall(self->mx_array, a_args, 2, nullptr));
        if (!off_arr) return nullptr;
    }
    Py_ssize_t n_new = off + 1;
    bool need_blk = (n_new >= 4 && (n_new % 4 == 0));
    PyRef off_blk;
    if (need_blk) {
        PyRef ob_py(PyLong_FromSsize_t(n_new - 4));
        if (!ob_py) return nullptr;
        PyObject* a_args[2] = {ob_py.p, self->mx_int32};
        off_blk.reset(PyObject_Vectorcall(self->mx_array, a_args, 2, nullptr));
        if (!off_blk) return nullptr;
    }

    // 5. Layer loop (standard T=1 OR recurrent-depth T>=2)
    if (!loop_spec) {
        for (int li = 0; li < self->n_layers; ++li) {
            if (!run_s1_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj,
                              ple_kv, ple_nc3, off, n_new, need_blk, off_arr.p,
                              need_blk ? off_blk.p : Py_None, tail_enabled, true)) {
                return nullptr;
            }
        }
    } else {
        // 5a. Prelude L0 .. core_start-1
        for (int li = 0; li < core_start; ++li) {
            if (!run_s1_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj,
                              ple_kv, ple_nc3, off, n_new, need_blk, off_arr.p,
                              need_blk ? off_blk.p : Py_None, tail_enabled, true)) {
                return nullptr;
            }
        }
        if (!flush_delayed_hc(self, h, px, pinj, true)) return nullptr;
        PyRef anchor = PyRef::borrow(h.p);

        // 5b. Core Pass 0: L[core_start .. core_end-1] using cache[core_start .. core_end-1]
        std::vector<PyRef> taps_prev(mixer_uses_taps ? static_cast<size_t>(self->n_layers) : 0);
        for (int li = core_start; li < core_end; ++li) {
            bool is_tap = mixer_uses_taps && (li < 64) && (((mixer_mask >> li) & 1ULL) != 0ULL);
            if (is_tap && !mixer_is_post) {
                if (!flush_delayed_hc(self, h, px, pinj, true)) return nullptr;
                taps_prev[li] = PyRef::borrow(h.p);
            }
            if (!run_s1_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj,
                              ple_kv, ple_nc3, off, n_new, need_blk, off_arr.p,
                              need_blk ? off_blk.p : Py_None, tail_enabled, false)) {
                return nullptr;
            }
            if (is_tap && mixer_is_post) {
                if (!flush_delayed_hc(self, h, px, pinj, true)) return nullptr;
                taps_prev[li] = PyRef::borrow(h.p);
            }
        }
        if (!flush_delayed_hc(self, h, px, pinj, true)) return nullptr;
        PyRef s_first = PyRef::borrow(h.p);
        PyRef s_prev = PyRef::borrow(h.p);
        PyRef s_penult = PyRef::borrow(h.p);

        // 5c. Extra Core Passes p = 1 .. num_passes-1
        int core_len = core_end - core_start;
        for (int p = 1; p < num_passes; ++p) {
            PyRef p_py(PyLong_FromLong(p));
            if (!p_py) return nullptr;
            PyObject* en_args[3] = {p_py.p, anchor.p, s_prev.p};
            h.reset(PyObject_Vectorcall(apply_entry_fn, en_args, 3, nullptr));
            if (!h) return nullptr;
            px = PyRef::borrow(self->zx);
            pinj = PyRef::borrow(self->zi);

            std::vector<PyRef> taps_cur(mixer_uses_taps ? static_cast<size_t>(self->n_layers) : 0);
            int base_slot = self->n_layers + (p - 1) * core_len;
            for (int li = core_start; li < core_end; ++li) {
                bool is_mx = (li < 64) && (((mixer_mask >> li) & 1ULL) != 0ULL);
                if (is_mx && !mixer_is_post) {
                    if (!flush_delayed_hc(self, h, px, pinj, true)) return nullptr;
                    if (mixer_uses_taps) taps_cur[li] = PyRef::borrow(h.p);
                    PyRef li_py(PyLong_FromLong(li));
                    if (!li_py) return nullptr;
                    PyObject* m_src = mixer_uses_taps ? taps_prev[li].p : s_prev.p;
                    if (!m_src) {
                        PyErr_SetString(PyExc_RuntimeError, "missing mixer tap state");
                        return nullptr;
                    }
                    PyObject* mx_args[4] = {p_py.p, li_py.p, h.p, m_src};
                    h.reset(PyObject_Vectorcall(apply_mixer_fn, mx_args, 4, nullptr));
                    if (!h) return nullptr;
                }
                PyObject* c_pass = PyList_GET_ITEM(cache, base_slot + (li - core_start));
                if (!run_s1_layer(self, li, c_pass, ids, h, px, pinj,
                                  ple_kv, ple_nc3, off, n_new, need_blk, off_arr.p,
                                  need_blk ? off_blk.p : Py_None, tail_enabled, false)) {
                    return nullptr;
                }
                if (is_mx && mixer_is_post) {
                    if (!flush_delayed_hc(self, h, px, pinj, true)) return nullptr;
                    if (mixer_uses_taps) taps_cur[li] = PyRef::borrow(h.p);
                    PyRef li_py(PyLong_FromLong(li));
                    if (!li_py) return nullptr;
                    PyObject* m_src = mixer_uses_taps ? taps_prev[li].p : s_prev.p;
                    if (!m_src) {
                        PyErr_SetString(PyExc_RuntimeError, "missing mixer tap state");
                        return nullptr;
                    }
                    PyObject* mx_args[4] = {p_py.p, li_py.p, h.p, m_src};
                    h.reset(PyObject_Vectorcall(apply_mixer_fn, mx_args, 4, nullptr));
                    if (!h) return nullptr;
                }
            }
            if (!flush_delayed_hc(self, h, px, pinj, true)) return nullptr;
            s_penult = std::move(s_prev);
            s_prev = PyRef::borrow(h.p);
            if (mixer_uses_taps) taps_prev = std::move(taps_cur);
        }

        // 5d. Exit postprocess (LoopCD-Hidden or halofx exit lerp)
        {
            PyObject* ex_args[3] = {s_prev.p, s_first.p, s_penult.p};
            h.reset(PyObject_Vectorcall(apply_exit_fn, ex_args, 3, nullptr));
            if (!h) return nullptr;
            px = PyRef::borrow(self->zx);
            pinj = PyRef::borrow(self->zi);
        }

        // 5e. Coda L[core_end .. n_layers-1]
        for (int li = core_end; li < self->n_layers; ++li) {
            if (!run_s1_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj,
                              ple_kv, ple_nc3, off, n_new, need_blk, off_arr.p,
                              need_blk ? off_blk.p : Py_None, tail_enabled, false)) {
                return nullptr;
            }
        }
    }

    if (capture_hidden && self->hc_mixer) {
        PyRef hm;
        if (px && pinj && !(px.p == self->zx && pinj.p == self->zi)) {
            PyObject* ij_args[3] = {h.p, px.p, pinj.p};
            hm.reset(PyObject_Vectorcall(self->l_inject, ij_args, 3, nullptr));
            if (!hm) return nullptr;
        } else {
            hm = PyRef::borrow(h.p);
        }
        PyRef out;
        if (!pinj && px && self->final_s1_ss) {
            PyObject* fin_args[2] = {h.p, px.p};
            out.reset(PyObject_Vectorcall(self->final_s1_ss, fin_args, 2, nullptr));
        } else if (!pinj && self->final_s1_noinj) {
            PyObject* fin_args[1] = {h.p};
            out.reset(PyObject_Vectorcall(self->final_s1_noinj, fin_args, 1, nullptr));
        } else {
            PyObject* mx_args[1] = {hm.p};
            out.reset(PyObject_Vectorcall(self->hc_mixer, mx_args, 1, nullptr));
        }
        if (!out) return nullptr;
        return PyTuple_Pack(2, out.p, hm.p);
    }
    if (!pinj) {
        if (px && self->final_s1_ss) {
            PyObject* fin_args[2] = {h.p, px.p};
            return PyObject_Vectorcall(self->final_s1_ss, fin_args, 2, nullptr);
        }
        if (self->final_s1_noinj) {
            PyObject* fin_args[1] = {h.p};
            return PyObject_Vectorcall(self->final_s1_noinj, fin_args, 1, nullptr);
        }
        if (self->hc_mixer) {
            PyObject* mx_args[1] = {h.p};
            return PyObject_Vectorcall(self->hc_mixer, mx_args, 1, nullptr);
        }
        PyObject* fin_args[3] = {h.p, self->zx, self->zi};
        return PyObject_Vectorcall(self->final_fast, fin_args, 3, nullptr);
    }
    if (!px) {
        px = PyRef::borrow(self->zx);
        pinj = PyRef::borrow(self->zi);
    }
    PyObject* fin_args[3] = {h.p, px.p, pinj.p};
    return PyObject_Vectorcall(self->final_fast, fin_args, 3, nullptr);
}

// Native C++ 40-layer canonical-S (2 <= S <= 64) verify forward pass:
//   runner.verify_forward(ids, cache, S, cap_dict_or_none, capture_hidden[, loop_spec])
static PyObject* runner_verify_forward(DecodeRunnerObj* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 5 || nargs > 6) {
        PyErr_SetString(PyExc_TypeError, "verify_forward(ids, cache, S, cap_dict_or_none, capture_hidden[, loop_spec]) takes 5 or 6 args");
        return nullptr;
    }
    PyObject* ids = args[0];
    PyObject* cache = args[1];
    Py_ssize_t S = 0;
    if (!parse_ssize_strict(args[2], S)) return nullptr;
    PyObject* cap_dict = (args[3] == Py_None) ? nullptr : args[3];
    bool capture_hidden = false;
    if (!parse_bool_strict(args[4], capture_hidden)) return nullptr;
    PyObject* loop_spec = (nargs >= 6 && args[5] != Py_None) ? args[5] : nullptr;

    if (!self->slots || self->n_layers <= 0 || !self->hc_mixer) {
        PyErr_SetString(PyExc_RuntimeError, "DecodeRunner verify_forward requires hc_mixer and initialized slots");
        return nullptr;
    }
    if (cap_dict && !PyDict_Check(cap_dict)) {
        PyErr_SetString(PyExc_TypeError, "cap_dict must be a dict or None");
        return nullptr;
    }

    int core_start = 0, core_end = 0, num_passes = 1;
    uint64_t mixer_mask = 0;
    bool mixer_is_post = false, mixer_uses_taps = false;
    PyObject *apply_entry_fn = nullptr, *apply_mixer_fn = nullptr, *apply_exit_fn = nullptr;
    if (loop_spec) {
        if (!PyTuple_Check(loop_spec) || PyTuple_GET_SIZE(loop_spec) != 9) {
            PyErr_SetString(PyExc_TypeError, "loop_spec must be a 9-tuple");
            return nullptr;
        }
        if (!parse_int_strict(PyTuple_GET_ITEM(loop_spec, 0), core_start) ||
            !parse_int_strict(PyTuple_GET_ITEM(loop_spec, 1), core_end) ||
            !parse_int_strict(PyTuple_GET_ITEM(loop_spec, 2), num_passes) ||
            !parse_u64_strict(PyTuple_GET_ITEM(loop_spec, 3), mixer_mask) ||
            !parse_bool_strict(PyTuple_GET_ITEM(loop_spec, 4), mixer_is_post) ||
            !parse_bool_strict(PyTuple_GET_ITEM(loop_spec, 5), mixer_uses_taps)) {
            return nullptr;
        }
        apply_entry_fn = PyTuple_GET_ITEM(loop_spec, 6);
        apply_mixer_fn = PyTuple_GET_ITEM(loop_spec, 7);
        apply_exit_fn = PyTuple_GET_ITEM(loop_spec, 8);
        if (core_start < 0 || core_end <= core_start || core_end > self->n_layers || num_passes < 2) {
            PyErr_SetString(PyExc_ValueError, "invalid loop_spec geometry");
            return nullptr;
        }
        Py_ssize_t want_n = static_cast<Py_ssize_t>(self->n_layers + (core_end - core_start) * (num_passes - 1));
        if (!PyList_Check(cache) || PyList_GET_SIZE(cache) != want_n) {
            PyErr_Format(PyExc_ValueError, "looped cache must have length %zd", want_n);
            return nullptr;
        }
    } else {
        if (!PyList_Check(cache) || PyList_GET_SIZE(cache) != self->n_layers) {
            PyErr_SetString(PyExc_ValueError, "cache must be a list of length n_layers");
            return nullptr;
        }
    }

    PyRef emb;
    {
        PyObject* e_args[1] = {ids};
        emb.reset(PyObject_Vectorcall(self->embed_tokens, e_args, 1, nullptr));
        if (!emb) return nullptr;
    }
    PyRef h;
    {
        PyObject* t_args[2] = {emb.p, self->tile_reps};
        h.reset(PyObject_Vectorcall(self->tile_fn, t_args, 2, nullptr));
        if (!h) return nullptr;
    }

    Py_ssize_t off = 0;
    {
        PyRef fa_c_ref = PyRef::borrow(PyList_GET_ITEM(cache, self->first_attention));
        PyObject* fa_c = fa_c_ref.p;
        if (has_true_attr(fa_c, G.s_is_live_paged)) {
            PyErr_SetString(PyExc_ValueError, "verify_forward does not support LivePagedCacheList directly");
            return nullptr;
        }
        PyRef fa_caches(PyObject_GetAttr(fa_c, G.s_caches));
        PyObject *kv0 = nullptr, *idx0 = nullptr;
        if (!fa_caches || !seq_get2(fa_caches.p, &kv0, &idx0)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "CacheList.caches must have >= 2 entries");
            return nullptr;
        }
        PyRef off_py(PyObject_GetAttr(kv0, G.s_offset));
        if (!off_py) return nullptr;
        off = PyLong_AsSsize_t(off_py.p);
        if (off == -1 && PyErr_Occurred()) return nullptr;
    }
    PyRef off_py(PyLong_FromSsize_t(off));
    if (!off_py) return nullptr;
    PyRef off_arr;
    {
        PyObject* a_args[2] = {off_py.p, self->mx_int32};
        off_arr.reset(PyObject_Vectorcall(self->mx_array, a_args, 2, nullptr));
        if (!off_arr) return nullptr;
    }
    PyRef S_py(PyLong_FromSsize_t(S));
    if (!S_py) return nullptr;

    PyRef px, pinj;
    bool use_all = (cap_dict != nullptr && S <= 3);

    if (!loop_spec) {
        for (int li = 0; li < self->n_layers; ++li) {
            if (!run_verify_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj,
                                  off_arr.p, S_py.p, cap_dict, use_all, true)) {
                return nullptr;
            }
        }
    } else {
        for (int li = 0; li < core_start; ++li) {
            if (!run_verify_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj,
                                  off_arr.p, S_py.p, cap_dict, use_all, true)) {
                return nullptr;
            }
        }
        if (!flush_delayed_hc(self, h, px, pinj, false)) return nullptr;
        PyRef anchor = PyRef::borrow(h.p);

        std::vector<PyRef> taps_prev(mixer_uses_taps ? static_cast<size_t>(self->n_layers) : 0);
        for (int li = core_start; li < core_end; ++li) {
            bool is_tap = mixer_uses_taps && (li < 64) && (((mixer_mask >> li) & 1ULL) != 0ULL);
            if (is_tap && !mixer_is_post) {
                if (!flush_delayed_hc(self, h, px, pinj, false)) return nullptr;
                taps_prev[li] = PyRef::borrow(h.p);
            }
            if (!run_verify_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj,
                                  off_arr.p, S_py.p, cap_dict, use_all, false)) {
                return nullptr;
            }
            if (is_tap && mixer_is_post) {
                if (!flush_delayed_hc(self, h, px, pinj, false)) return nullptr;
                taps_prev[li] = PyRef::borrow(h.p);
            }
        }
        if (!flush_delayed_hc(self, h, px, pinj, false)) return nullptr;
        PyRef s_first = PyRef::borrow(h.p);
        PyRef s_prev = PyRef::borrow(h.p);
        PyRef s_penult = PyRef::borrow(h.p);

        int core_len = core_end - core_start;
        for (int p = 1; p < num_passes; ++p) {
            PyRef p_py(PyLong_FromLong(p));
            if (!p_py) return nullptr;
            PyObject* en_args[3] = {p_py.p, anchor.p, s_prev.p};
            h.reset(PyObject_Vectorcall(apply_entry_fn, en_args, 3, nullptr));
            if (!h) return nullptr;
            px.reset();
            pinj.reset();

            std::vector<PyRef> taps_cur(mixer_uses_taps ? static_cast<size_t>(self->n_layers) : 0);
            int base_slot = self->n_layers + (p - 1) * core_len;
            for (int li = core_start; li < core_end; ++li) {
                bool is_mx = (li < 64) && (((mixer_mask >> li) & 1ULL) != 0ULL);
                if (is_mx && !mixer_is_post) {
                    if (!flush_delayed_hc(self, h, px, pinj, false)) return nullptr;
                    if (mixer_uses_taps) taps_cur[li] = PyRef::borrow(h.p);
                    PyRef li_py(PyLong_FromLong(li));
                    if (!li_py) return nullptr;
                    PyObject* m_src = mixer_uses_taps ? taps_prev[li].p : s_prev.p;
                    if (!m_src) {
                        PyErr_SetString(PyExc_RuntimeError, "missing mixer tap state");
                        return nullptr;
                    }
                    PyObject* mx_args[4] = {p_py.p, li_py.p, h.p, m_src};
                    h.reset(PyObject_Vectorcall(apply_mixer_fn, mx_args, 4, nullptr));
                    if (!h) return nullptr;
                }
                PyObject* c_pass = PyList_GET_ITEM(cache, base_slot + (li - core_start));
                if (!run_verify_layer(self, li, c_pass, ids, h, px, pinj,
                                      off_arr.p, S_py.p, cap_dict, use_all, false)) {
                    return nullptr;
                }
                if (is_mx && mixer_is_post) {
                    if (!flush_delayed_hc(self, h, px, pinj, false)) return nullptr;
                    if (mixer_uses_taps) taps_cur[li] = PyRef::borrow(h.p);
                    PyRef li_py(PyLong_FromLong(li));
                    if (!li_py) return nullptr;
                    PyObject* m_src = mixer_uses_taps ? taps_prev[li].p : s_prev.p;
                    if (!m_src) {
                        PyErr_SetString(PyExc_RuntimeError, "missing mixer tap state");
                        return nullptr;
                    }
                    PyObject* mx_args[4] = {p_py.p, li_py.p, h.p, m_src};
                    h.reset(PyObject_Vectorcall(apply_mixer_fn, mx_args, 4, nullptr));
                    if (!h) return nullptr;
                }
            }
            if (!flush_delayed_hc(self, h, px, pinj, false)) return nullptr;
            s_penult = std::move(s_prev);
            s_prev = PyRef::borrow(h.p);
            if (mixer_uses_taps) taps_prev = std::move(taps_cur);
        }

        {
            PyObject* ex_args[3] = {s_prev.p, s_first.p, s_penult.p};
            h.reset(PyObject_Vectorcall(apply_exit_fn, ex_args, 3, nullptr));
            if (!h) return nullptr;
            px.reset();
            pinj.reset();
        }

        for (int li = core_end; li < self->n_layers; ++li) {
            if (!run_verify_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj,
                                  off_arr.p, S_py.p, cap_dict, use_all, false)) {
                return nullptr;
            }
        }
    }

    if (px && pinj) {
        PyObject* ij_args[3] = {h.p, px.p, pinj.p};
        h.reset(PyObject_Vectorcall(self->l_inject, ij_args, 3, nullptr));
        if (!h) return nullptr;
    }
    PyObject* mx_args[1] = {h.p};
    PyRef res(PyObject_Vectorcall(self->hc_mixer, mx_args, 1, nullptr));
    if (!res) return nullptr;
    if (capture_hidden) {
        return PyTuple_Pack(2, res.p, h.p);
    }
    return res.release();
}

static PyMethodDef runner_methods[] = {
    {"decode_ready", as_pycfunc(runner_decode_ready), METH_FASTCALL, "Fast C-level decode_ready check."},
    {"decode_ready_looped", as_pycfunc(runner_decode_ready_looped), METH_FASTCALL, "Fast C-level decode_ready check for looped extra-pass caches."},
    {"forward", as_pycfunc(runner_forward), METH_FASTCALL, "Native C++ 40-layer S=1 decode forward (optional looped core)."},
    {"verify_forward", as_pycfunc(runner_verify_forward), METH_FASTCALL, "Native C++ 40-layer S=2..64 verify forward (optional looped core)."},
    {nullptr, nullptr, 0, nullptr},
};

static PyTypeObject DecodeRunnerType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "_qwen4_native.DecodeRunner",
    .tp_basicsize = sizeof(DecodeRunnerObj),
    .tp_dealloc = reinterpret_cast<destructor>(runner_dealloc),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_doc = "Native C++ 40-layer S=1 decode orchestrator using flat LayerSlot table + PyObject_Vectorcall.",
    .tp_traverse = reinterpret_cast<traverseproc>(runner_traverse),
    .tp_clear = reinterpret_cast<inquiry>(runner_clear),
    .tp_methods = runner_methods,
    .tp_init = reinterpret_cast<initproc>(runner_init),
    .tp_new = PyType_GenericNew,
};

// =========================================================================
// 5b. Native C++ BatchKVTail + BatchDecodeRunner (B=2..16, S=1 multi-agent)
//     Strictly lossless bit-exact C++20 mirror of batch_decode.py eliminating
//     Python CPU orchestration overhead (~1.7-1.9 ms/step) across 40 layers.
// =========================================================================

static constexpr int MB_MAX_B = 16;

struct BatchKVTailObj {
    PyObject_HEAD
    Py_ssize_t base_idx;
    Py_ssize_t length;
    int B;
    int32_t base_off[MB_MAX_B];
    int32_t lp_list[MB_MAX_B];
    int32_t base_nb[MB_MAX_B];
    int32_t tail_nb[MB_MAX_B];
    PyObject* py_base_off;
    PyObject* py_lp_list;
    PyObject* py_base_nb;
    PyObject* base_off_arr;
    PyObject* base_nb_arr;
    PyObject* kv_k;
    PyObject* kv_v;
    PyObject* raw_ring;
    PyObject* idx_v;
    PyObject* kv_cache;
    PyObject* idx_cache;
};

static bool parse_i32_seq_and_list(
    PyObject* seq_obj, int32_t* dst, int expected_B, int* out_B, PyObject** out_list, const char* name
) {
    PyRef fast(PySequence_Fast(seq_obj, "expected a sequence of integers"));
    if (!fast) return false;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast.p);
    if (n < 1 || n > MB_MAX_B || (expected_B > 0 && n != expected_B)) {
        PyErr_Format(PyExc_ValueError, "%s length %zd out of range (expected %d, max %d)", name, n, expected_B, MB_MAX_B);
        return false;
    }
    PyRef lst;
    if (out_list) {
        lst.reset(PyList_New(n));
        if (!lst) return false;
    }
    PyObject** items = PySequence_Fast_ITEMS(fast.p);
    for (Py_ssize_t i = 0; i < n; ++i) {
        long v = PyLong_AsLong(items[i]);
        if (v == -1 && PyErr_Occurred()) return false;
        dst[i] = static_cast<int32_t>(v);
        if (out_list) {
            PyObject* num = PyLong_FromLong(v);
            if (!num) return false;
            PyList_SET_ITEM(lst.p, i, num);
        }
    }
    if (out_B) *out_B = static_cast<int>(n);
    if (out_list) *out_list = lst.release();
    return true;
}

static int batch_kvtail_traverse(BatchKVTailObj* self, visitproc visit, void* arg) {
    Py_VISIT(self->py_base_off);
    Py_VISIT(self->py_lp_list);
    Py_VISIT(self->py_base_nb);
    Py_VISIT(self->base_off_arr);
    Py_VISIT(self->base_nb_arr);
    Py_VISIT(self->kv_k);
    Py_VISIT(self->kv_v);
    Py_VISIT(self->raw_ring);
    Py_VISIT(self->idx_v);
    Py_VISIT(self->kv_cache);
    Py_VISIT(self->idx_cache);
    return 0;
}

static int batch_kvtail_clear(BatchKVTailObj* self) {
    self->B = 0;
    self->length = 0;
    Py_CLEAR(self->py_base_off);
    Py_CLEAR(self->py_lp_list);
    Py_CLEAR(self->py_base_nb);
    Py_CLEAR(self->base_off_arr);
    Py_CLEAR(self->base_nb_arr);
    Py_CLEAR(self->kv_k);
    Py_CLEAR(self->kv_v);
    Py_CLEAR(self->raw_ring);
    Py_CLEAR(self->idx_v);
    Py_CLEAR(self->kv_cache);
    Py_CLEAR(self->idx_cache);
    return 0;
}

static void batch_kvtail_dealloc(BatchKVTailObj* self) {
    PyObject_GC_UnTrack(self);
    batch_kvtail_clear(self);
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static int batch_kvtail_init(BatchKVTailObj* self, PyObject* args, PyObject* /*kwds*/) {
    Py_ssize_t base_idx = 0;
    Py_ssize_t length = 0;
    PyObject *bo_obj, *lp_obj, *bnb_obj, *kk, *kv, *rr, *iv, *kc, *ic, *boa, *bnba;
    PyObject* tnb_obj = Py_None;
    if (!PyArg_ParseTuple(
            args, "nOOOOOOOOOOO|nO",
            &base_idx, &bo_obj, &lp_obj, &bnb_obj,
            &kk, &kv, &rr, &iv, &kc, &ic, &boa, &bnba,
            &length, &tnb_obj)) {
        return -1;
    }
    if (length < 0) {
        PyErr_SetString(PyExc_ValueError, "BatchKVTail length must be >= 0");
        return -1;
    }
    int B = 0;
    int32_t tmp_bo[MB_MAX_B] = {};
    int32_t tmp_lp[MB_MAX_B] = {};
    int32_t tmp_bnb[MB_MAX_B] = {};
    int32_t tmp_tnb[MB_MAX_B] = {};
    PyRef py_bo, py_lp, py_bnb;
    {
        PyObject* raw = nullptr;
        if (!parse_i32_seq_and_list(bo_obj, tmp_bo, 0, &B, &raw, "base_off")) return -1;
        py_bo.reset(raw);
    }
    {
        PyObject* raw = nullptr;
        if (!parse_i32_seq_and_list(lp_obj, tmp_lp, B, nullptr, &raw, "lp_list")) return -1;
        py_lp.reset(raw);
    }
    {
        PyObject* raw = nullptr;
        if (!parse_i32_seq_and_list(bnb_obj, tmp_bnb, B, nullptr, &raw, "base_nb")) return -1;
        py_bnb.reset(raw);
    }
    if (tnb_obj != Py_None) {
        if (!parse_i32_seq_and_list(tnb_obj, tmp_tnb, B, nullptr, nullptr, "tail_nb")) return -1;
    }
    self->base_idx = base_idx;
    self->length = length;
    self->B = B;
    std::memcpy(self->base_off, tmp_bo, sizeof(tmp_bo));
    std::memcpy(self->lp_list, tmp_lp, sizeof(tmp_lp));
    std::memcpy(self->base_nb, tmp_bnb, sizeof(tmp_bnb));
    std::memcpy(self->tail_nb, tmp_tnb, sizeof(tmp_tnb));
    Py_XSETREF(self->py_base_off, py_bo.release());
    Py_XSETREF(self->py_lp_list, py_lp.release());
    Py_XSETREF(self->py_base_nb, py_bnb.release());
    Py_XSETREF(self->base_off_arr, Py_XNewRef(boa));
    Py_XSETREF(self->base_nb_arr, Py_XNewRef(bnba));
    Py_XSETREF(self->kv_k, Py_XNewRef(kk));
    Py_XSETREF(self->kv_v, Py_XNewRef(kv));
    Py_XSETREF(self->raw_ring, Py_XNewRef(rr));
    Py_XSETREF(self->idx_v, Py_XNewRef(iv));
    Py_XSETREF(self->kv_cache, Py_XNewRef(kc));
    Py_XSETREF(self->idx_cache, Py_XNewRef(ic));
    return 0;
}

static PyObject* batch_kvtail_get_base_off(BatchKVTailObj* self, void*) {
    if (!self->py_base_off) Py_RETURN_NONE;
    return Py_NewRef(self->py_base_off);
}

static PyObject* batch_kvtail_get_lp_list(BatchKVTailObj* self, void*) {
    if (!self->py_lp_list) Py_RETURN_NONE;
    return Py_NewRef(self->py_lp_list);
}

static PyObject* batch_kvtail_get_base_nb(BatchKVTailObj* self, void*) {
    if (!self->py_base_nb) Py_RETURN_NONE;
    return Py_NewRef(self->py_base_nb);
}

static PyObject* batch_kvtail_get_tail_nb(BatchKVTailObj* self, void*) {
    PyObject* lst = PyList_New(self->B);
    if (!lst) return nullptr;
    for (int i = 0; i < self->B; ++i) {
        PyObject* num = PyLong_FromLong(self->tail_nb[i]);
        if (!num) { Py_DECREF(lst); return nullptr; }
        PyList_SET_ITEM(lst, i, num);
    }
    return lst;
}

static int batch_kvtail_set_tail_nb(BatchKVTailObj* self, PyObject* val, void*) {
    if (!val) {
        PyErr_SetString(PyExc_TypeError, "cannot delete tail_nb attribute");
        return -1;
    }
    int32_t tmp[MB_MAX_B] = {};
    if (!parse_i32_seq_and_list(val, tmp, self->B, nullptr, nullptr, "tail_nb")) return -1;
    std::memcpy(self->tail_nb, tmp, static_cast<size_t>(self->B) * sizeof(int32_t));
    return 0;
}

static PyObject* batch_kvtail_get_raw_ring(BatchKVTailObj* self, void*) {
    if (!self->raw_ring) {
        PyErr_SetString(PyExc_AttributeError, "raw_ring");
        return nullptr;
    }
    return Py_NewRef(self->raw_ring);
}

static int batch_kvtail_set_raw_ring(BatchKVTailObj* self, PyObject* val, void*) {
    if (!val) {
        PyErr_SetString(PyExc_TypeError, "cannot delete raw_ring attribute");
        return -1;
    }
    Py_XSETREF(self->raw_ring, Py_NewRef(val));
    return 0;
}

static PyObject* batch_kvtail_get_idx_v(BatchKVTailObj* self, void*) {
    if (!self->idx_v) {
        PyErr_SetString(PyExc_AttributeError, "idx_v");
        return nullptr;
    }
    return Py_NewRef(self->idx_v);
}

static int batch_kvtail_set_idx_v(BatchKVTailObj* self, PyObject* val, void*) {
    if (!val) {
        PyErr_SetString(PyExc_TypeError, "cannot delete idx_v attribute");
        return -1;
    }
    Py_XSETREF(self->idx_v, Py_NewRef(val));
    return 0;
}

static PyGetSetDef batch_kvtail_getset[] = {
    {"base_off", reinterpret_cast<getter>(batch_kvtail_get_base_off), nullptr, nullptr, nullptr},
    {"lp_list", reinterpret_cast<getter>(batch_kvtail_get_lp_list), nullptr, nullptr, nullptr},
    {"base_nb", reinterpret_cast<getter>(batch_kvtail_get_base_nb), nullptr, nullptr, nullptr},
    {"tail_nb", reinterpret_cast<getter>(batch_kvtail_get_tail_nb), reinterpret_cast<setter>(batch_kvtail_set_tail_nb), nullptr, nullptr},
    {"raw_ring", reinterpret_cast<getter>(batch_kvtail_get_raw_ring), reinterpret_cast<setter>(batch_kvtail_set_raw_ring), nullptr, nullptr},
    {"idx_v", reinterpret_cast<getter>(batch_kvtail_get_idx_v), reinterpret_cast<setter>(batch_kvtail_set_idx_v), nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

static PyMemberDef batch_kvtail_members[] = {
    {"base_idx", T_PYSSIZET, offsetof(BatchKVTailObj, base_idx), 0, nullptr},
    {"length", T_PYSSIZET, offsetof(BatchKVTailObj, length), 0, nullptr},
    {"base_off_arr", T_OBJECT_EX, offsetof(BatchKVTailObj, base_off_arr), READONLY, nullptr},
    {"base_nb_arr", T_OBJECT_EX, offsetof(BatchKVTailObj, base_nb_arr), READONLY, nullptr},
    {"kv_k", T_OBJECT_EX, offsetof(BatchKVTailObj, kv_k), READONLY, nullptr},
    {"kv_v", T_OBJECT_EX, offsetof(BatchKVTailObj, kv_v), READONLY, nullptr},
    {"kv_cache", T_OBJECT_EX, offsetof(BatchKVTailObj, kv_cache), READONLY, nullptr},
    {"idx_cache", T_OBJECT_EX, offsetof(BatchKVTailObj, idx_cache), READONLY, nullptr},
    {nullptr, 0, 0, 0, nullptr},
};

static PyObject* batch_kvtail_reduce(BatchKVTailObj* self, PyObject* /*args*/) {
    PyRef tnb(batch_kvtail_get_tail_nb(self, nullptr));
    if (!tnb) return nullptr;
    return Py_BuildValue(
        "(O(nOOOOOOOOOOOnO))",
        reinterpret_cast<PyObject*>(Py_TYPE(self)),
        self->base_idx,
        self->py_base_off ? self->py_base_off : Py_None,
        self->py_lp_list ? self->py_lp_list : Py_None,
        self->py_base_nb ? self->py_base_nb : Py_None,
        self->kv_k ? self->kv_k : Py_None,
        self->kv_v ? self->kv_v : Py_None,
        self->raw_ring ? self->raw_ring : Py_None,
        self->idx_v ? self->idx_v : Py_None,
        self->kv_cache ? self->kv_cache : Py_None,
        self->idx_cache ? self->idx_cache : Py_None,
        self->base_off_arr ? self->base_off_arr : Py_None,
        self->base_nb_arr ? self->base_nb_arr : Py_None,
        self->length,
        tnb.p
    );
}

static PyMethodDef batch_kvtail_methods[] = {
    {"__reduce__", reinterpret_cast<PyCFunction>(batch_kvtail_reduce), METH_NOARGS, "Pickle/deepcopy support."},
    {nullptr, nullptr, 0, nullptr},
};

static PyTypeObject BatchKVTailType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "_qwen4_native.BatchKVTail",
    .tp_basicsize = sizeof(BatchKVTailObj),
    .tp_dealloc = reinterpret_cast<destructor>(batch_kvtail_dealloc),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_doc = "Native C struct for Zero-CoW immutable-base multi-agent BatchKV/indexer tail buffer.",
    .tp_traverse = reinterpret_cast<traverseproc>(batch_kvtail_traverse),
    .tp_clear = reinterpret_cast<inquiry>(batch_kvtail_clear),
    .tp_methods = batch_kvtail_methods,
    .tp_members = batch_kvtail_members,
    .tp_getset = batch_kvtail_getset,
    .tp_init = reinterpret_cast<initproc>(batch_kvtail_init),
    .tp_new = PyType_GenericNew,
};

struct BatchLayerSlot {
    bool is_linear;
    bool has_ple;
    bool sparse_attention;
    int R;
    int block_topk;
    int token_budget;
    PyObject* py_R;
    PyObject* py_block_topk;
    PyObject* py_token_budget;
    PyObject* layer_obj;
    PyObject* ple_module;
    PyObject* ple_embed_kv;
    PyObject* ple_tail_inj;
    PyObject* ple_tail_noinj;
    PyObject* dn_inj;
    PyObject* dn_noinj;
    PyObject* dn_ss;
    PyObject* pre_att;
    PyObject* pre_noinj;
    PyObject* pre_att_ss;
    PyObject* post_dense;
    PyObject* post_gated;
    PyObject* idx_step_fn;
    PyObject* idx_step_nopool_fn;
    PyObject* idxr;
};

struct BatchDecodeRunnerObj {
    PyObject_HEAD
    int n_layers;
    int first_attention;
    int hc;
    int max_B;
    int tail_min_ctx;
    int tail_cap;
    BatchLayerSlot* slots;
    int* ple_layers;
    int n_ple;
    // Owned global callables & constants
    PyObject* embed_tokens;
    PyObject* reshape_fn;
    PyObject* tile_fn;
    PyObject* tile_reps;
    PyObject* l_inject;
    PyObject* hc_mixer;
    PyObject* final_mb_inj;
    PyObject* final_mb_noinj;
    PyObject* final_mb_ss;
    PyObject* mx_array;
    PyObject* mx_int32;
    PyObject* mx_float16;
    PyObject* arrays_cache_type;
    PyObject* cache_list_type;
    PyObject* batch_kv_type;
    PyObject* batch_q8_kv_type;
    PyObject* batch_compact_idx_type;
    PyObject* idx_step_mb;
    PyObject* qsa_topk_mb;
    PyObject* flash_decode_mb;
    PyObject* ensure_mb_tail;
    PyObject* flush_all_tails;
    PyObject* att_nontail;
    PyObject* att_paged;
};

static int mb_runner_traverse(BatchDecodeRunnerObj* self, visitproc visit, void* arg) {
    if (self->slots) {
        for (int i = 0; i < self->n_layers; ++i) {
            auto& s = self->slots[i];
            Py_VISIT(s.py_R); Py_VISIT(s.py_block_topk); Py_VISIT(s.py_token_budget);
            Py_VISIT(s.layer_obj); Py_VISIT(s.ple_module);
            Py_VISIT(s.ple_embed_kv); Py_VISIT(s.ple_tail_inj); Py_VISIT(s.ple_tail_noinj);
            Py_VISIT(s.dn_inj); Py_VISIT(s.dn_noinj); Py_VISIT(s.dn_ss);
            Py_VISIT(s.pre_att); Py_VISIT(s.pre_noinj); Py_VISIT(s.pre_att_ss);
            Py_VISIT(s.post_dense); Py_VISIT(s.post_gated);
            Py_VISIT(s.idx_step_fn); Py_VISIT(s.idx_step_nopool_fn); Py_VISIT(s.idxr);
        }
    }
    Py_VISIT(self->embed_tokens); Py_VISIT(self->reshape_fn);
    Py_VISIT(self->tile_fn); Py_VISIT(self->tile_reps);
    Py_VISIT(self->l_inject); Py_VISIT(self->hc_mixer);
    Py_VISIT(self->final_mb_inj); Py_VISIT(self->final_mb_noinj); Py_VISIT(self->final_mb_ss);
    Py_VISIT(self->mx_array); Py_VISIT(self->mx_int32); Py_VISIT(self->mx_float16);
    Py_VISIT(self->arrays_cache_type); Py_VISIT(self->cache_list_type);
    Py_VISIT(self->batch_kv_type); Py_VISIT(self->batch_q8_kv_type);
    Py_VISIT(self->batch_compact_idx_type);
    Py_VISIT(self->idx_step_mb); Py_VISIT(self->qsa_topk_mb);
    Py_VISIT(self->flash_decode_mb);
    Py_VISIT(self->ensure_mb_tail); Py_VISIT(self->flush_all_tails);
    Py_VISIT(self->att_nontail); Py_VISIT(self->att_paged);
    return 0;
}

static int mb_runner_clear(BatchDecodeRunnerObj* self) {
    if (self->slots) {
        BatchLayerSlot* old_slots = self->slots;
        int nl = self->n_layers;
        self->slots = nullptr;
        self->n_layers = 0;
        for (int i = 0; i < nl; ++i) {
            auto& s = old_slots[i];
            Py_XDECREF(s.py_R); Py_XDECREF(s.py_block_topk); Py_XDECREF(s.py_token_budget);
            Py_XDECREF(s.layer_obj); Py_XDECREF(s.ple_module);
            Py_XDECREF(s.ple_embed_kv); Py_XDECREF(s.ple_tail_inj); Py_XDECREF(s.ple_tail_noinj);
            Py_XDECREF(s.dn_inj); Py_XDECREF(s.dn_noinj); Py_XDECREF(s.dn_ss);
            Py_XDECREF(s.pre_att); Py_XDECREF(s.pre_noinj); Py_XDECREF(s.pre_att_ss);
            Py_XDECREF(s.post_dense); Py_XDECREF(s.post_gated);
            Py_XDECREF(s.idx_step_fn); Py_XDECREF(s.idx_step_nopool_fn); Py_XDECREF(s.idxr);
        }
        std::free(old_slots);
    } else {
        self->n_layers = 0;
    }
    if (self->ple_layers) {
        std::free(self->ple_layers);
        self->ple_layers = nullptr;
    }
    self->n_ple = 0;
    Py_CLEAR(self->embed_tokens); Py_CLEAR(self->reshape_fn);
    Py_CLEAR(self->tile_fn); Py_CLEAR(self->tile_reps);
    Py_CLEAR(self->l_inject); Py_CLEAR(self->hc_mixer);
    Py_CLEAR(self->final_mb_inj); Py_CLEAR(self->final_mb_noinj); Py_CLEAR(self->final_mb_ss);
    Py_CLEAR(self->mx_array); Py_CLEAR(self->mx_int32); Py_CLEAR(self->mx_float16);
    Py_CLEAR(self->arrays_cache_type); Py_CLEAR(self->cache_list_type);
    Py_CLEAR(self->batch_kv_type); Py_CLEAR(self->batch_q8_kv_type);
    Py_CLEAR(self->batch_compact_idx_type);
    Py_CLEAR(self->idx_step_mb); Py_CLEAR(self->qsa_topk_mb);
    Py_CLEAR(self->flash_decode_mb);
    Py_CLEAR(self->ensure_mb_tail); Py_CLEAR(self->flush_all_tails);
    Py_CLEAR(self->att_nontail); Py_CLEAR(self->att_paged);
    return 0;
}

static void mb_runner_dealloc(BatchDecodeRunnerObj* self) {
    PyObject_GC_UnTrack(self);
    mb_runner_clear(self);
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static int mb_runner_init(BatchDecodeRunnerObj* self, PyObject* args, PyObject* /*kwds*/) {
    PyObject *slots_seq, *globals_dict;
    int first_attn, hc, max_B, tail_min_ctx, tail_cap;
    if (!PyArg_ParseTuple(args, "OOiiiii", &slots_seq, &globals_dict,
                          &first_attn, &hc, &max_B, &tail_min_ctx, &tail_cap)) {
        return -1;
    }
    if (tail_cap < 1 || tail_cap > 256) {
        PyErr_SetString(PyExc_ValueError, "tail_cap must be in 1..256");
        return -1;
    }
    if (max_B < 2 || max_B > MB_MAX_B) {
        PyErr_Format(PyExc_ValueError, "max_B must be in 2..%d", MB_MAX_B);
        return -1;
    }
    if (!PyDict_Check(globals_dict)) {
        PyErr_SetString(PyExc_TypeError, "globals must be a dict");
        return -1;
    }
    if (self->slots) {
        PyErr_SetString(PyExc_RuntimeError, "BatchDecodeRunner is already initialised");
        return -1;
    }
    PyRef fast_s(PySequence_Fast(slots_seq, "slots must be a sequence"));
    if (!fast_s) return -1;
    int nl = static_cast<int>(PySequence_Fast_GET_SIZE(fast_s.p));
    if (nl < 1 || first_attn < 0 || first_attn >= nl) {
        PyErr_SetString(PyExc_ValueError, "first_attention must index a slot");
        return -1;
    }
    self->n_layers = nl;
    self->first_attention = first_attn;
    self->hc = hc;
    self->max_B = max_B;
    self->tail_min_ctx = tail_min_ctx;
    self->tail_cap = tail_cap;
    self->slots = static_cast<BatchLayerSlot*>(std::calloc(static_cast<size_t>(nl), sizeof(BatchLayerSlot)));
    self->ple_layers = static_cast<int*>(std::calloc(static_cast<size_t>(nl > 0 ? nl : 1), sizeof(int)));
    self->n_ple = 0;
    if (!self->slots || !self->ple_layers) {
        mb_runner_clear(self);
        PyErr_NoMemory();
        return -1;
    }

    auto get_req = [&](const char* key) -> PyObject* {
        PyObject* v = PyDict_GetItemString(globals_dict, key);
        if (!v) {
            if (!PyErr_Occurred()) PyErr_Format(PyExc_KeyError, "missing global '%s'", key);
            return nullptr;
        }
        Py_INCREF(v);
        return v;
    };
    auto get_opt = [&](const char* key) -> PyObject* {
        PyObject* v = PyDict_GetItemString(globals_dict, key);
        if (!v || v == Py_None) return nullptr;
        Py_INCREF(v);
        return v;
    };

    if (!(self->embed_tokens = get_req("embed_tokens")) ||
        !(self->reshape_fn = get_req("reshape_fn")) ||
        !(self->tile_fn = get_req("tile_fn")) ||
        !(self->tile_reps = Py_BuildValue("(iii)", 1, 1, hc)) ||
        !(self->l_inject = get_req("l_inject")) ||
        !(self->hc_mixer = get_req("hc_mixer"))) {
        mb_runner_clear(self);
        return -1;
    }
    self->final_mb_inj = get_opt("final_mb_inj");
    self->final_mb_noinj = get_opt("final_mb_noinj");
    {
        auto get_opt_any = [&](std::initializer_list<const char*> keys) -> PyObject* {
            for (const char* k : keys) {
                PyObject* v = PyDict_GetItemString(globals_dict, k);
                if (v && v != Py_None) { Py_INCREF(v); return v; }
            }
            return nullptr;
        };
        self->final_mb_ss = get_opt_any({"final_mb_ss", "final_ss", "_mb_final_ss_fn", "mb_final_ss_fn"});
        if (!self->final_mb_ss) {
            PyObject* inner_obj = PyDict_GetItemString(globals_dict, "inner");
            if (inner_obj) {
                self->final_mb_ss = get_opt_attr_ref(inner_obj, G.s__mb_final_ss_fn);
                if (PyErr_Occurred()) { mb_runner_clear(self); return -1; }
            }
        }
    }
    if (!(self->mx_array = get_req("mx_array")) ||
        !(self->mx_int32 = get_req("mx_int32"))) {
        mb_runner_clear(self);
        return -1;
    }
    self->mx_float16 = get_opt("mx_float16");
    self->arrays_cache_type = get_opt("arrays_cache_type");
    self->cache_list_type = get_opt("cache_list_type");
    if (!(self->batch_kv_type = get_req("batch_kv_type"))) {
        mb_runner_clear(self);
        return -1;
    }
    self->batch_q8_kv_type = get_opt("batch_q8_kv_type");
    self->batch_compact_idx_type = get_opt("batch_compact_idx_type");
    if (!(self->idx_step_mb = get_req("idx_step_mb")) ||
        !(self->qsa_topk_mb = get_req("qsa_topk_mb")) ||
        !(self->flash_decode_mb = get_req("flash_decode_mb")) ||
        !(self->ensure_mb_tail = get_req("ensure_mb_tail")) ||
        !(self->flush_all_tails = get_req("flush_all_tails")) ||
        !(self->att_nontail = get_req("att_nontail"))) {
        mb_runner_clear(self);
        return -1;
    }
    self->att_paged = get_opt("att_paged");

    PyObject** items = PySequence_Fast_ITEMS(fast_s.p);
    for (int i = 0; i < nl; ++i) {
        PyObject* d = items[i];
        if (!PyDict_Check(d)) {
            PyErr_Format(PyExc_TypeError, "slot %d must be a dict", i);
            mb_runner_clear(self);
            return -1;
        }
        for (const char* key : {"is_linear", "has_ple", "sparse_attention", "R", "block_topk", "token_budget"}) {
            if (!PyDict_GetItemString(d, key)) {
                PyErr_Format(PyExc_KeyError, "slot %d lacks '%s'", i, key);
                mb_runner_clear(self);
                return -1;
            }
        }
        auto& s = self->slots[i];
        if (!parse_bool_strict(PyDict_GetItemString(d, "is_linear"), s.is_linear) ||
            !parse_bool_strict(PyDict_GetItemString(d, "has_ple"), s.has_ple) ||
            !parse_bool_strict(PyDict_GetItemString(d, "sparse_attention"), s.sparse_attention) ||
            !parse_int_strict(PyDict_GetItemString(d, "R"), s.R) ||
            !parse_int_strict(PyDict_GetItemString(d, "block_topk"), s.block_topk) ||
            !parse_int_strict(PyDict_GetItemString(d, "token_budget"), s.token_budget) ||
            !(s.py_R = PyLong_FromLong(s.R)) ||
            !(s.py_block_topk = PyLong_FromLong(s.block_topk)) ||
            !(s.py_token_budget = PyLong_FromLong(s.token_budget))) {
            mb_runner_clear(self);
            return -1;
        }

        auto opt_ref = [&](const char* k) -> PyObject* {
            PyObject* v = PyDict_GetItemString(d, k);
            if (!v || v == Py_None) return nullptr;
            Py_INCREF(v);
            return v;
        };
        auto opt_ref_any = [&](std::initializer_list<const char*> keys) -> PyObject* {
            for (const char* k : keys) {
                PyObject* v = PyDict_GetItemString(d, k);
                if (v && v != Py_None) { Py_INCREF(v); return v; }
            }
            return nullptr;
        };
        s.layer_obj = opt_ref("layer_obj");
        s.ple_module = opt_ref("ple_module");
        s.ple_embed_kv = opt_ref("ple_embed_kv");
        s.ple_tail_inj = opt_ref("ple_tail_inj");
        s.ple_tail_noinj = opt_ref("ple_tail_noinj");
        s.dn_inj = opt_ref("dn_inj");
        s.dn_noinj = opt_ref("dn_noinj");
        if (s.is_linear) {
            s.dn_ss = opt_ref_any({"dn_ss", "_mb_dn_ss_fn", "mb_dn_ss_fn"});
            if (!s.dn_ss && s.layer_obj) {
                s.dn_ss = get_opt_attr_ref(s.layer_obj, G.s__mb_dn_ss_fn);
                if (PyErr_Occurred()) { mb_runner_clear(self); return -1; }
            }
        }
        s.pre_att = opt_ref("pre_att");
        s.pre_noinj = opt_ref("pre_noinj");
        if (!s.is_linear) {
            s.pre_att_ss = opt_ref_any({"pre_att_ss", "pre_attn_ss", "_mb_att_pre_ss_fn", "mb_att_pre_ss_fn"});
            if (!s.pre_att_ss && s.layer_obj) {
                s.pre_att_ss = get_opt_attr_ref(s.layer_obj, G.s__mb_att_pre_ss_fn);
                if (PyErr_Occurred()) { mb_runner_clear(self); return -1; }
            }
        }
        s.post_dense = opt_ref("post_dense");
        s.post_gated = opt_ref("post_gated");
        s.idx_step_fn = opt_ref("idx_step_fn");
        if (!s.is_linear) {
            s.idx_step_nopool_fn = opt_ref_any({"idx_step_nopool_fn", "_mb_idx_step_nopool_fn", "mb_idx_step_nopool_fn"});
            if (!s.idx_step_nopool_fn && s.layer_obj) {
                s.idx_step_nopool_fn = get_opt_attr_ref(s.layer_obj, G.s__mb_idx_step_nopool_fn);
                if (PyErr_Occurred()) { mb_runner_clear(self); return -1; }
            }
        }
        s.idxr = opt_ref("idxr");
        if (PyErr_Occurred()) { mb_runner_clear(self); return -1; }
        if (s.has_ple && s.ple_embed_kv) {
            self->ple_layers[self->n_ple++] = i;
        }
        if ((s.is_linear ? (!s.dn_inj || !s.dn_noinj)
                         : (!s.pre_att || !s.pre_noinj || !s.post_dense || !s.post_gated || !s.idxr || !s.layer_obj || s.R != 4)) ||
            (s.has_ple && !s.ple_module) ||
            (s.ple_embed_kv && (!s.ple_tail_inj || !s.ple_tail_noinj))) {
            PyErr_Format(PyExc_ValueError, "slot %d lacks a required callable or has R != 4", i);
            mb_runner_clear(self);
            return -1;
        }
    }
    return 0;
}

static inline bool check_mb_ids(PyObject* ids, int max_B, int* out_B) {
    PyRef shape(PyObject_GetAttr(ids, G.s_shape));
    if (!shape || !PyTuple_CheckExact(shape.p) || PyTuple_GET_SIZE(shape.p) != 2) {
        PyErr_Clear();
        return false;
    }
    long B = 0, S = 0;
    if (!parse_long_strict(PyTuple_GET_ITEM(shape.p, 0), B) ||
        !parse_long_strict(PyTuple_GET_ITEM(shape.p, 1), S)) {
        PyErr_Clear();
        return false;
    }
    if (B < 2 || B > max_B || S != 1) return false;
    *out_B = static_cast<int>(B);
    return true;
}

static inline PyObject* obj_dict_ptr(PyObject* obj) {
    PyObject** dptr = _PyObject_GetDictPtr(obj);
    return (dptr && *dptr && PyDict_CheckExact(*dptr)) ? *dptr : nullptr;
}

static inline bool is_exact_batch_kv(const BatchDecodeRunnerObj* self, PyObject* kv) {
    PyObject* tp = reinterpret_cast<PyObject*>(Py_TYPE(kv));
    return (tp == self->batch_kv_type) || (self->batch_q8_kv_type && tp == self->batch_q8_kv_type);
}

static inline bool is_exact_batch_idx(const BatchDecodeRunnerObj* self, PyObject* idx) {
    PyObject* tp = reinterpret_cast<PyObject*>(Py_TYPE(idx));
    return (tp == self->batch_kv_type) ||
           (self->batch_compact_idx_type && tp == self->batch_compact_idx_type) ||
           (self->batch_q8_kv_type && tp == self->batch_q8_kv_type);
}

static bool check_mb_slot_ready(const BatchDecodeRunnerObj* self, const BatchLayerSlot& sl, PyObject* c, int B) {
    if (!c || c == Py_None) return false;
    if (sl.is_linear) {
        if (self->arrays_cache_type && reinterpret_cast<PyObject*>(Py_TYPE(c)) == self->arrays_cache_type) {
            PyObject* d = obj_dict_ptr(c);
            if (d) {
                PyObject* clist = PyDict_GetItem(d, G.s_cache);
                if (!clist || !PyList_Check(clist) || PyList_GET_SIZE(clist) < 2) return false;
                PyObject* c0 = PyList_GET_ITEM(clist, 0);
                PyObject* c1 = PyList_GET_ITEM(clist, 1);
                if (c0 == Py_None || c1 == Py_None) return false;
                PyObject* lens = PyDict_GetItem(d, G.s_lengths);
                if (lens && lens != Py_None) return false;
                PyObject* lp = PyDict_GetItem(d, G.s_left_padding);
                if (lp && lp != Py_None) return false;
                PyRef c0_shp(PyObject_GetAttr(c0, G.s_shape));
                if (!c0_shp || !PyTuple_CheckExact(c0_shp.p) || PyTuple_GET_SIZE(c0_shp.p) < 1) {
                    PyErr_Clear();
                    return false;
                }
                long c0_b = PyLong_AsLong(PyTuple_GET_ITEM(c0_shp.p, 0));
                if (PyErr_Occurred() || c0_b != B) {
                    PyErr_Clear();
                    return false;
                }
                return true;
            }
        }
        PyRef clist(PyObject_GetAttr(c, G.s_cache));
        if (!clist || !PyList_Check(clist.p) || PyList_GET_SIZE(clist.p) < 2) {
            PyErr_Clear();
            return false;
        }
        PyObject* c0 = PyList_GET_ITEM(clist.p, 0);
        PyObject* c1 = PyList_GET_ITEM(clist.p, 1);
        if (c0 == Py_None || c1 == Py_None) return false;
        PyRef c0_shp(PyObject_GetAttr(c0, G.s_shape));
        if (!c0_shp || !PyTuple_CheckExact(c0_shp.p) || PyTuple_GET_SIZE(c0_shp.p) < 1) {
            PyErr_Clear();
            return false;
        }
        long c0_b = PyLong_AsLong(PyTuple_GET_ITEM(c0_shp.p, 0));
        if (PyErr_Occurred() || c0_b != B) {
            PyErr_Clear();
            return false;
        }
        if (has_non_none_attr(c, G.s_lengths) || has_non_none_attr(c, G.s_left_padding)) return false;
        return true;
    }

    // Fast dict path for exact CacheList + exact BatchKVCache / BatchQ8KVCache (zero AttributeError churn!)
    if (self->cache_list_type && reinterpret_cast<PyObject*>(Py_TYPE(c)) == self->cache_list_type) {
        PyObject* cd = obj_dict_ptr(c);
        if (cd) {
            PyObject* lp_flag = PyDict_GetItem(cd, G.s_is_live_paged);
            if (lp_flag) {
                int rv = PyObject_IsTrue(lp_flag);
                if (rv != 0) {
                    if (rv < 0) PyErr_Clear();
                    return false;
                }
            }
            PyObject* ctup = PyDict_GetItem(cd, G.s_caches);
            PyObject *kv = nullptr, *idx = nullptr;
            if (!ctup || !seq_get2(ctup, &kv, &idx)) return false;
            if (is_exact_batch_kv(self, kv) && is_exact_batch_idx(self, idx)) {
                PyObject* kvd = obj_dict_ptr(kv);
                PyObject* ixd = obj_dict_ptr(idx);
                if (kvd && ixd) {
                    if (PyDict_GetItem(kvd, G.s_bits) != nullptr) return false;
                    PyObject* rp0 = PyDict_GetItem(kvd, G.s_right_padding);
                    if (rp0 && rp0 != Py_None) return false;
                    PyObject* rp1 = PyDict_GetItem(ixd, G.s_right_padding);
                    if (rp1 && rp1 != Py_None) return false;
                    PyObject* kv_lp = PyDict_GetItem(kvd, G.s_left_padding);
                    if (!kv_lp || kv_lp == Py_None) return false;
                    PyObject* kv_off = PyDict_GetItem(kvd, G.s_offset);
                    if (!kv_off || kv_off == Py_None) return false;
                    PyRef off_shp(PyObject_GetAttr(kv_off, G.s_shape));
                    if (!off_shp || !PyTuple_CheckExact(off_shp.p) || PyTuple_GET_SIZE(off_shp.p) != 1) {
                        PyErr_Clear();
                        return false;
                    }
                    long kv_b = PyLong_AsLong(PyTuple_GET_ITEM(off_shp.p, 0));
                    if (PyErr_Occurred() || kv_b != B) {
                        PyErr_Clear();
                        return false;
                    }
                    return true;
                }
            }
        }
    }

    // Fast path for BatchPagedCacheList (zero-copy ragged 4K paged multi-agent QSA!)
    if (self->att_paged != nullptr && has_true_attr(c, G.s_is_batch_paged)) {
        if (has_non_none_attr(c, G.s_right_padding)) return false;
        PyRef bs_obj(PyObject_GetAttr(c, G.s_batch_size));
        if (!bs_obj) { PyErr_Clear(); return false; }
        long bs = PyLong_AsLong(bs_obj.p);
        if (PyErr_Occurred() || bs != B) { PyErr_Clear(); return false; }
        return true;
    }

    PyRef ctup(PyObject_GetAttr(c, G.s_caches));
    PyObject *kv = nullptr, *idx = nullptr;
    if (!ctup || !seq_get2(ctup.p, &kv, &idx)) {
        PyErr_Clear();
        return false;
    }
    if (!is_exact_batch_kv(self, kv)) {
        int inst = PyObject_IsInstance(kv, self->batch_kv_type);
        if (inst <= 0) {
            PyErr_Clear();
            return false;
        }
    }
    if (has_true_attr(c, G.s_is_live_paged) || has_any_attr(kv, G.s_bits)) return false;
    if (has_non_none_attr(kv, G.s_right_padding) || has_non_none_attr(idx, G.s_right_padding)) return false;
    PyRef kv_off(PyObject_GetAttr(kv, G.s_offset));
    if (!kv_off || kv_off.p == Py_None) { PyErr_Clear(); return false; }
    PyRef off_shp(PyObject_GetAttr(kv_off.p, G.s_shape));
    if (!off_shp || !PyTuple_CheckExact(off_shp.p) || PyTuple_GET_SIZE(off_shp.p) != 1) {
        PyErr_Clear();
        return false;
    }
    long kv_b = PyLong_AsLong(PyTuple_GET_ITEM(off_shp.p, 0));
    if (PyErr_Occurred() || kv_b != B) {
        PyErr_Clear();
        return false;
    }
    if (!has_non_none_attr(kv, G.s_left_padding)) return false;
    return true;
}

static bool check_mb_ready(BatchDecodeRunnerObj* self, PyObject* ids, PyObject* cache_obj) {
    if (!self->slots || self->n_layers <= 0) return false;
    if (!PyList_Check(cache_obj) || PyList_GET_SIZE(cache_obj) != self->n_layers) return false;
    int B = 0;
    if (!check_mb_ids(ids, self->max_B, &B)) return false;
    for (int i = 0; i < self->n_layers; ++i) {
        if (!check_mb_slot_ready(self, self->slots[i], PyList_GET_ITEM(cache_obj, i), B)) return false;
    }
    return true;
}

static bool check_mb_ready_looped(
    BatchDecodeRunnerObj* self, PyObject* ids, PyObject* cache_obj,
    int core_start, int core_end, int num_passes
) {
    if (!self->slots || self->n_layers <= 0) return false;
    if (core_start < 0 || core_end <= core_start || core_end > self->n_layers || num_passes < 1) return false;
    int core_len = core_end - core_start;
    Py_ssize_t want_n = static_cast<Py_ssize_t>(self->n_layers + core_len * (num_passes - 1));
    if (!PyList_Check(cache_obj) || PyList_GET_SIZE(cache_obj) != want_n) return false;
    int B = 0;
    if (!check_mb_ids(ids, self->max_B, &B)) return false;
    for (int i = 0; i < self->n_layers; ++i) {
        if (!check_mb_slot_ready(self, self->slots[i], PyList_GET_ITEM(cache_obj, i), B)) return false;
    }
    for (int p = 1; p < num_passes; ++p) {
        int base_idx = self->n_layers + (p - 1) * core_len;
        for (int j = 0; j < core_len; ++j) {
            if (!check_mb_slot_ready(self, self->slots[core_start + j], PyList_GET_ITEM(cache_obj, base_idx + j), B)) {
                return false;
            }
        }
    }
    return true;
}

static PyObject* mb_runner_ready(BatchDecodeRunnerObj* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "ready(ids, cache) takes 2 args");
        return nullptr;
    }
    if (check_mb_ready(self, args[0], args[1])) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

static PyObject* mb_runner_ready_looped(BatchDecodeRunnerObj* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 5) {
        PyErr_SetString(PyExc_TypeError, "ready_looped(ids, cache, core_start, core_end, num_passes) takes 5 args");
        return nullptr;
    }
    int cs = 0, ce = 0, np = 0;
    if (!parse_int_strict(args[2], cs) ||
        !parse_int_strict(args[3], ce) ||
        !parse_int_strict(args[4], np)) {
        return nullptr;
    }
    if (check_mb_ready_looped(self, args[0], args[1], cs, ce, np)) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

struct IntVecArrCache {
    static constexpr int MAX_ENTRIES = 8;
    int count = 0;
    int32_t keys[MAX_ENTRIES][MB_MAX_B];
    PyRef arrs[MAX_ENTRIES];
    PyRef lists[MAX_ENTRIES];

    bool get_or_make(
        const int32_t* vals, int B, bool want_list,
        PyObject* mx_array, PyObject* mx_int32,
        PyRef& out_arr, PyRef* out_list = nullptr
    ) {
        for (int i = 0; i < count; ++i) {
            if (std::memcmp(keys[i], vals, static_cast<size_t>(B) * sizeof(int32_t)) == 0) {
                out_arr = PyRef::borrow(arrs[i].p);
                if (out_list) {
                    if (!lists[i]) {
                        PyRef pl(PyList_New(B));
                        if (!pl) return false;
                        for (int b = 0; b < B; ++b) {
                            PyObject* num = PyLong_FromLong(vals[b]);
                            if (!num) return false;
                            PyList_SET_ITEM(pl.p, b, num);
                        }
                        lists[i] = std::move(pl);
                    }
                    *out_list = PyRef::borrow(lists[i].p);
                }
                return true;
            }
        }
        PyRef pl(PyList_New(B));
        if (!pl) return false;
        for (int b = 0; b < B; ++b) {
            PyObject* num = PyLong_FromLong(vals[b]);
            if (!num) return false;
            PyList_SET_ITEM(pl.p, b, num);
        }
        PyObject* a_args[2] = {pl.p, mx_int32};
        PyRef arr(PyObject_Vectorcall(mx_array, a_args, 2, nullptr));
        if (!arr) return false;

        int slot = (count < MAX_ENTRIES) ? count++ : (MAX_ENTRIES - 1);
        std::memcpy(keys[slot], vals, static_cast<size_t>(B) * sizeof(int32_t));
        arrs[slot] = std::move(arr);
        if (want_list) lists[slot] = std::move(pl);
        else lists[slot].reset();

        out_arr = PyRef::borrow(arrs[slot].p);
        if (out_list) *out_list = PyRef::borrow(lists[slot].p);
        return true;
    }
};

struct BatchStepCtx {
    int B = 0;
    bool use_sparse = false;
    int32_t off_c[MB_MAX_B] = {};
    PyObject* off_b = nullptr;  // borrowed (owned by caller)
    PyRef off_list_py;
    PyRef lp_list_py;
    PyRef kv_len_list_py;
    PyRef new_off_arr;
    PyRef lp_arr_i32;
    PyRef dense_mask;
    Py_ssize_t cached_idx = -1;
    PyRef cached_idx_py;
    IntVecArrCache tnb_cache;
    IntVecArrCache nb_cache;

    PyObject* get_idx_py(Py_ssize_t v) {
        if (cached_idx == v && cached_idx_py) return cached_idx_py.p;
        PyRef p(PyLong_FromSsize_t(v));
        if (!p) return nullptr;
        cached_idx = v;
        cached_idx_py = std::move(p);
        return cached_idx_py.p;
    }
};

static inline bool mb_flush_delayed_hc(BatchDecodeRunnerObj* self, PyRef& h, PyRef& px, PyRef& pinj) {
    if (px && pinj) {
        PyObject* ij_args[3] = {h.p, px.p, pinj.p};
        h.reset(PyObject_Vectorcall(self->l_inject, ij_args, 3, nullptr));
        if (!h) return false;
        px.reset();
        pinj.reset();
    } else {
        // v16 fused ss_part mode (px && !pinj): h ALREADY contains post-inject hout (zero extra dispatch!).
        px.reset();
        pinj.reset();
    }
    return true;
}

static bool run_mb_layer(
    BatchDecodeRunnerObj* self, int li, PyObject* c, PyObject* ids,
    PyRef& h, PyRef& px, PyRef& pinj,
    const std::vector<PyRef>& ple_kv, const std::vector<PyRef>& ple_nc3,
    BatchStepCtx& ctx, bool run_ple
) {
    const auto& sl = self->slots[li];

    if (run_ple && sl.has_ple) {
        if (ple_kv[li]) {
            PyRef clist(PyObject_GetAttr(c, G.s_cache));
            if (!clist || !list_n(clist.p, 4, "ArraysCache.cache (PLE)")) return false;
            PyObject* c2 = PyList_GET_ITEM(clist.p, 2);
            PyRef pt_out;
            if (px && pinj) {
                PyObject* pt_args[5] = {h.p, px.p, pinj.p, ple_kv[li].p, c2};
                pt_out.reset(PyObject_Vectorcall(sl.ple_tail_inj, pt_args, 5, nullptr));
                px.reset();
                pinj.reset();
            } else {
                // v16 defensive guard: if px && !pinj, h is ALREADY post-inject hout!
                px.reset();
                pinj.reset();
                PyObject* pt_args[3] = {h.p, ple_kv[li].p, c2};
                pt_out.reset(PyObject_Vectorcall(sl.ple_tail_noinj, pt_args, 3, nullptr));
            }
            if (!pt_out || !tuple_n(pt_out.p, 2, "ple_tail_mb")) return false;
            h = PyRef::borrow(PyTuple_GET_ITEM(pt_out.p, 0));
            list_replace_item(clist.p, 2, PyTuple_GET_ITEM(pt_out.p, 1));
            list_replace_item(clist.p, 3, ple_nc3[li].p);
        } else {
            if (!mb_flush_delayed_hc(self, h, px, pinj)) return false;
            PyObject* r1_args[2] = {h.p, G.shape_B_1_m1[ctx.B]};
            PyRef h_b(PyObject_Vectorcall(self->reshape_fn, r1_args, 2, nullptr));
            if (!h_b) return false;
            PyObject* pm_args[4] = {h_b.p, ids, c, Py_None};
            PyRef ple_add(PyObject_Vectorcall(sl.ple_module, pm_args, 3, G.kwnames_mask));
            if (!ple_add) return false;
            h_b.reset(PyNumber_Add(h_b.p, ple_add.p));
            if (!h_b) return false;
            PyObject* r2_args[2] = {h_b.p, G.shape_1_B_m1[ctx.B]};
            h.reset(PyObject_Vectorcall(self->reshape_fn, r2_args, 2, nullptr));
            if (!h) return false;
        }
    }

    if (sl.is_linear) {
        PyRef clist_ref;
        PyObject* clist = nullptr;
        if (self->arrays_cache_type && reinterpret_cast<PyObject*>(Py_TYPE(c)) == self->arrays_cache_type) {
            if (PyObject* d = obj_dict_ptr(c)) clist = PyDict_GetItem(d, G.s_cache);
        }
        if (!clist) {
            clist_ref.reset(PyObject_GetAttr(c, G.s_cache));
            clist = clist_ref.p;
        }
        if (!clist || !list_n(clist, 2, "ArraysCache.cache")) return false;
        PyObject* cs = PyList_GET_ITEM(clist, 0);
        PyObject* ss = PyList_GET_ITEM(clist, 1);
        PyRef out;
        if (px && pinj) {
            PyObject* f_args[5] = {h.p, px.p, pinj.p, cs, ss};
            out.reset(PyObject_Vectorcall(sl.dn_inj, f_args, 5, nullptr));
        } else if (px && !pinj && sl.dn_ss) {
            PyObject* f_args[4] = {h.p, px.p, cs, ss};
            out.reset(PyObject_Vectorcall(sl.dn_ss, f_args, 4, nullptr));
        } else {
            PyObject* f_args[3] = {h.p, cs, ss};
            out.reset(PyObject_Vectorcall(sl.dn_noinj, f_args, 3, nullptr));
        }
        if (!out || !tuple_n(out.p, 5, "mb_dn")) return false;
        h = PyRef::borrow(PyTuple_GET_ITEM(out.p, 0));
        PyObject* r1 = PyTuple_GET_ITEM(out.p, 1);
        PyObject* r2 = PyTuple_GET_ITEM(out.p, 2);
        px = (r1 == Py_None) ? PyRef() : PyRef::borrow(r1);
        pinj = (r2 == Py_None) ? PyRef() : PyRef::borrow(r2);
        list_replace_item(clist, 0, PyTuple_GET_ITEM(out.p, 3));
        list_replace_item(clist, 1, PyTuple_GET_ITEM(out.p, 4));
        return true;
    }

    PyRef pa_out;
    if (px && pinj) {
        PyObject* pa_args[4] = {h.p, px.p, pinj.p, ctx.off_b};
        pa_out.reset(PyObject_Vectorcall(sl.pre_att, pa_args, 4, nullptr));
    } else if (px && !pinj && sl.pre_att_ss) {
        PyObject* pa_args[3] = {h.p, px.p, ctx.off_b};
        pa_out.reset(PyObject_Vectorcall(sl.pre_att_ss, pa_args, 3, nullptr));
    } else {
        PyObject* pa_args[2] = {h.p, ctx.off_b};
        pa_out.reset(PyObject_Vectorcall(sl.pre_noinj, pa_args, 2, nullptr));
    }
    if (!pa_out || !tuple_n(pa_out.p, 8, "mb_pre_att")) return false;
    h = PyRef::borrow(PyTuple_GET_ITEM(pa_out.p, 0));
    PyObject* inject = PyTuple_GET_ITEM(pa_out.p, 1);
    PyObject* q = PyTuple_GET_ITEM(pa_out.p, 2);
    PyObject* k = PyTuple_GET_ITEM(pa_out.p, 3);
    PyObject* v = PyTuple_GET_ITEM(pa_out.p, 4);
    PyObject* gate = PyTuple_GET_ITEM(pa_out.p, 5);
    PyObject* iq = PyTuple_GET_ITEM(pa_out.p, 6);
    PyObject* raw_k = PyTuple_GET_ITEM(pa_out.p, 7);

    // Zero-copy ragged 4K paged multi-agent QSA attention path (`BatchPagedCacheList`)
    if (self->att_paged != nullptr &&
        reinterpret_cast<PyObject*>(Py_TYPE(c)) != self->cache_list_type &&
        has_true_attr(c, G.s_is_batch_paged)) {
        PyObject* pg_args[13] = {
            sl.layer_obj, c, h.p, inject, q, k, v, gate, iq, raw_k,
            ctx.off_b, ctx.use_sparse ? Py_True : Py_False, sl.post_gated,
        };
        PyRef pg_out(PyObject_Vectorcall(self->att_paged, pg_args, 13, nullptr));
        if (!pg_out || !tuple_n(pg_out.p, 3, "att_paged")) return false;
        h = PyRef::borrow(PyTuple_GET_ITEM(pg_out.p, 0));
        PyObject* r1 = PyTuple_GET_ITEM(pg_out.p, 1);
        PyObject* r2 = PyTuple_GET_ITEM(pg_out.p, 2);
        px = (r1 == Py_None) ? PyRef() : PyRef::borrow(r1);
        pinj = (r2 == Py_None) ? PyRef() : PyRef::borrow(r2);
        return true;
    }

    PyRef ctup_ref;
    PyObject* ctup = nullptr;
    PyObject* cd = (self->cache_list_type && reinterpret_cast<PyObject*>(Py_TYPE(c)) == self->cache_list_type)
                       ? obj_dict_ptr(c) : nullptr;
    if (cd) ctup = PyDict_GetItem(cd, G.s_caches);
    if (!ctup) {
        ctup_ref.reset(PyObject_GetAttr(c, G.s_caches));
        ctup = ctup_ref.p;
    }
    PyObject *kv_cache = nullptr, *idx_cache = nullptr;
    if (!ctup || !seq_get2(ctup, &kv_cache, &idx_cache)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "CacheList.caches must have >= 2 entries");
        return false;
    }

    bool exact_kv = is_exact_batch_kv(self, kv_cache);
    bool exact_idx = (self->batch_compact_idx_type &&
                      reinterpret_cast<PyObject*>(Py_TYPE(idx_cache)) == self->batch_compact_idx_type);
    PyObject* kvd = exact_kv ? obj_dict_ptr(kv_cache) : nullptr;
    PyObject* ixd = exact_idx ? obj_dict_ptr(idx_cache) : nullptr;

    bool is_compact_mb = exact_idx ? true : has_true_attr(idx_cache, G.s_batch_compact_idx);
    PyRef kv_keys_ref;
    PyObject* kv_keys = kvd ? PyDict_GetItem(kvd, G.s_keys) : nullptr;
    if (!kv_keys) {
        kv_keys_ref.reset(PyObject_GetAttr(kv_cache, G.s_keys));
        if (!kv_keys_ref) return false;
        kv_keys = kv_keys_ref.p;
    }
    bool use_tail = false;
    PyRef tail_ref;
    Py_ssize_t kv_idx = 0;
    if (sl.R == 4 && is_compact_mb && kv_keys != Py_None) {
        PyRef idx_obj_ref;
        PyObject* idx_obj = kvd ? PyDict_GetItem(kvd, G.s__idx) : nullptr;
        if (!idx_obj) {
            idx_obj_ref.reset(PyObject_GetAttr(kv_cache, G.s__idx));
            if (!idx_obj_ref) return false;
            idx_obj = idx_obj_ref.p;
        }
        kv_idx = PyLong_AsSsize_t(idx_obj);
        if (kv_idx == -1 && PyErr_Occurred()) return false;
        if (cd) {
            PyObject* tb = PyDict_GetItem(cd, G.s_mb_tail);
            if (tb) tail_ref = PyRef::borrow(tb);
        } else {
            tail_ref.reset(PyObject_GetAttr(c, G.s_mb_tail));
            if (!tail_ref) PyErr_Clear();
        }
        bool has_tail = (tail_ref && tail_ref.p != Py_None);
        use_tail = (ctx.use_sparse || kv_idx >= self->tail_min_ctx || has_tail);
    }

    if (use_tail) {
        BatchKVTailObj* tail = nullptr;
        bool refreshed_tail = false;
        if (tail_ref && Py_IS_TYPE(tail_ref.p, &BatchKVTailType)) {
            auto* cand = reinterpret_cast<BatchKVTailObj*>(tail_ref.p);
            if (cand->kv_cache == kv_cache &&
                cand->idx_cache == idx_cache &&
                cand->B == ctx.B &&
                cand->base_idx + cand->length == kv_idx &&
                cand->length >= 0 &&
                cand->length < self->tail_cap) {
                tail = cand;
            }
        }
        if (!tail) {
            PyObject* et_args[6] = {c, kv_cache, idx_cache, ctx.off_list_py.p, ctx.lp_list_py.p, sl.py_R};
            tail_ref.reset(PyObject_Vectorcall(self->ensure_mb_tail, et_args, 6, nullptr));
            if (!tail_ref) return false;
            if (!Py_IS_TYPE(tail_ref.p, &BatchKVTailType)) {
                PyErr_SetString(PyExc_TypeError, "_ensure_mb_tail must return _qwen4_native.BatchKVTail");
                return false;
            }
            tail = reinterpret_cast<BatchKVTailObj*>(tail_ref.p);
            refreshed_tail = true;
        }
        if (!tail->kv_k || !tail->kv_v || !tail->raw_ring || !tail->idx_v ||
            !tail->kv_cache || !tail->idx_cache || !tail->py_base_off ||
            !tail->py_base_nb || !tail->base_off_arr || !tail->base_nb_arr ||
            tail->B != ctx.B) {
            PyErr_SetString(PyExc_RuntimeError, "BatchKVTail is not initialised or mismatched");
            return false;
        }
        Py_ssize_t pos = tail->length;
        if (pos < 0 || pos >= self->tail_cap) {
            PyErr_SetString(PyExc_RuntimeError, "BatchKVTail length out of range");
            return false;
        }
        PyObject* sl1 = G.slice_1[pos];
        if (PyObject_SetItem(tail->kv_k, sl1, k) < 0) return false;
        if (PyObject_SetItem(tail->kv_v, sl1, v) < 0) return false;

        int32_t new_tnb[MB_MAX_B];
        int32_t nb_c[MB_MAX_B];
        bool any_pool = false;
        for (int bi = 0; bi < ctx.B; ++bi) {
            bool do_pool = (((static_cast<int64_t>(ctx.off_c[bi]) + 1) % sl.R) == 0);
            if (do_pool) any_pool = true;
            new_tnb[bi] = tail->tail_nb[bi] + (do_pool ? 1 : 0);
            nb_c[bi] = tail->base_nb[bi] + new_tnb[bi];
        }

        PyRef tnb_prev_arr;
        if (!ctx.tnb_cache.get_or_make(tail->tail_nb, ctx.B, false, self->mx_array, self->mx_int32, tnb_prev_arr)) {
            return false;
        }
        PyRef is_out;
        if (!any_pool && sl.idx_step_nopool_fn) {
            PyObject* is_args[5] = {raw_k, tail->raw_ring, tail->idx_v, ctx.off_b, tnb_prev_arr.p};
            is_out.reset(PyObject_Vectorcall(sl.idx_step_nopool_fn, is_args, 5, nullptr));
        } else if (sl.idx_step_fn) {
            PyObject* is_args[5] = {raw_k, tail->raw_ring, tail->idx_v, ctx.off_b, tnb_prev_arr.p};
            is_out.reset(PyObject_Vectorcall(sl.idx_step_fn, is_args, 5, nullptr));
        } else {
            PyObject* is_args[6] = {sl.idxr, raw_k, tail->raw_ring, tail->idx_v, ctx.off_b, tnb_prev_arr.p};
            is_out.reset(PyObject_Vectorcall(self->idx_step_mb, is_args, 6, nullptr));
        }
        if (!is_out || !tuple_n(is_out.p, 2, "idx_step_mb_v12")) return false;

        Py_ssize_t new_len = pos + 1;
        Py_ssize_t new_idx = tail->base_idx + new_len;
        PyObject* new_idx_py = ctx.get_idx_py(new_idx);
        if (!new_idx_py) return false;

        if (kvd) {
            if (PyDict_SetItem(kvd, G.s__idx, new_idx_py) < 0) return false;
            if (PyDict_SetItem(kvd, G.s_offset, ctx.new_off_arr.p) < 0) return false;
        } else {
            if (PyObject_SetAttr(kv_cache, G.s__idx, new_idx_py) < 0) return false;
            if (PyObject_SetAttr(kv_cache, G.s_offset, ctx.new_off_arr.p) < 0) return false;
        }
        if (ixd) {
            if (PyDict_SetItem(ixd, G.s__idx, new_idx_py) < 0) return false;
            if (PyDict_SetItem(ixd, G.s_offset, ctx.new_off_arr.p) < 0) return false;
        } else {
            if (PyObject_SetAttr(idx_cache, G.s__idx, new_idx_py) < 0) return false;
            if (PyObject_SetAttr(idx_cache, G.s_offset, ctx.new_off_arr.p) < 0) return false;
        }
        Py_XSETREF(tail->raw_ring, Py_NewRef(PyTuple_GET_ITEM(is_out.p, 0)));
        Py_XSETREF(tail->idx_v, Py_NewRef(PyTuple_GET_ITEM(is_out.p, 1)));
        std::memcpy(tail->tail_nb, new_tnb, static_cast<size_t>(ctx.B) * sizeof(int32_t));
        tail->length = new_len;

        if (refreshed_tail) {
            kv_keys_ref.reset(PyObject_GetAttr(kv_cache, G.s_keys));
            if (!kv_keys_ref) return false;
            kv_keys = kv_keys_ref.p;
        }
        PyRef kv_vals_ref;
        PyObject* kv_vals = kvd ? PyDict_GetItem(kvd, G.s_values) : nullptr;
        if (!kv_vals) {
            kv_vals_ref.reset(PyObject_GetAttr(kv_cache, G.s_values));
            if (!kv_vals_ref) return false;
            kv_vals = kv_vals_ref.p;
        }

        PyRef top;
        if (ctx.use_sparse) {
            PyRef idx_vals_ref;
            PyObject* idx_vals = ixd ? PyDict_GetItem(ixd, G.s_values) : nullptr;
            if (!idx_vals) {
                idx_vals_ref.reset(PyObject_GetAttr(idx_cache, G.s_values));
                if (!idx_vals_ref) return false;
                idx_vals = idx_vals_ref.p;
            }
            PyRef nb_arr, nb_list_py;
            if (!ctx.nb_cache.get_or_make(nb_c, ctx.B, true, self->mx_array, self->mx_int32, nb_arr, &nb_list_py)) {
                return false;
            }
            PyObject* top_args[9] = {
                iq, idx_vals, tail->idx_v, nb_list_py.p, tail->py_base_nb,
                sl.py_block_topk, sl.py_R,
                nb_arr.p, tail->base_nb_arr,
            };
            top.reset(PyObject_Vectorcall(self->qsa_topk_mb, top_args, 7, G.kwnames_qsa_mb));
            if (!top) return false;
        } else {
            top = PyRef::borrow(Py_None);
        }

        PyObject* fl_args[15] = {
            q, kv_keys, kv_vals, gate, top.p,
            ctx.kv_len_list_py.p, tail->py_base_off, ctx.lp_list_py.p,
            tail->kv_k, tail->kv_v, sl.py_R, sl.py_token_budget,
            ctx.new_off_arr.p, tail->base_off_arr, ctx.lp_arr_i32.p,
        };
        PyRef gated(PyObject_Vectorcall(self->flash_decode_mb, fl_args, 8, G.kwnames_flash_mb));
        if (!gated) return false;

        PyObject* po_args[3] = {h.p, gated.p, inject};
        PyRef po_out(PyObject_Vectorcall(sl.post_gated, po_args, 3, nullptr));
        if (!po_out || !tuple_n(po_out.p, 3, "mb_post_gated")) return false;
        h = PyRef::borrow(PyTuple_GET_ITEM(po_out.p, 0));
        PyObject* r1 = PyTuple_GET_ITEM(po_out.p, 1);
        PyObject* r2 = PyTuple_GET_ITEM(po_out.p, 2);
        px = (r1 == Py_None) ? PyRef() : PyRef::borrow(r1);
        pinj = (r2 == Py_None) ? PyRef() : PyRef::borrow(r2);
        return true;
    }

    // Non-tail fallback (empty kv_cache.keys or legacy non-compact BatchKVCache indexer)
    if (!ctx.use_sparse && !ctx.dense_mask) {
        PyRef mm_fn(PyObject_GetAttr(kv_cache, G.s_make_mask));
        if (!mm_fn) return false;
        PyObject* mm_args[1] = {G.py_one};
        ctx.dense_mask.reset(PyObject_Vectorcall(mm_fn.p, mm_args, 1, nullptr));
        if (!ctx.dense_mask) return false;
    }
    PyObject* nt_args[18] = {
        sl.layer_obj, c, h.p, inject, q, k, v, gate, iq, raw_k,
        G.py_int[ctx.B], ctx.off_list_py.p, ctx.lp_list_py.p,
        ctx.use_sparse ? Py_True : Py_False,
        ctx.dense_mask ? ctx.dense_mask.p : Py_None,
        is_compact_mb ? Py_True : Py_False,
        sl.post_dense, sl.post_gated,
    };
    PyRef nt_out(PyObject_Vectorcall(self->att_nontail, nt_args, 18, nullptr));
    if (!nt_out || !tuple_n(nt_out.p, 3, "att_nontail")) return false;
    h = PyRef::borrow(PyTuple_GET_ITEM(nt_out.p, 0));
    PyObject* r1 = PyTuple_GET_ITEM(nt_out.p, 1);
    PyObject* r2 = PyTuple_GET_ITEM(nt_out.p, 2);
    px = (r1 == Py_None) ? PyRef() : PyRef::borrow(r1);
    pinj = (r2 == Py_None) ? PyRef() : PyRef::borrow(r2);
    return true;
}

static inline bool is_same_dtype(PyObject* dt, PyObject* target) {
    if (dt == target) return true;
    int eq = PyObject_RichCompareBool(dt, target, Py_EQ);
    if (eq < 0) return false;
    return eq == 1;
}

// Native C++ 40-layer B=2..16, S=1 multi-agent decode forward:
//   runner.forward(ids, cache[, loop_spec])
static PyObject* mb_runner_forward(BatchDecodeRunnerObj* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 2 || nargs > 3) {
        PyErr_SetString(PyExc_TypeError, "forward(ids, cache[, loop_spec]) takes 2 or 3 args");
        return nullptr;
    }
    PyObject* ids = args[0];
    PyObject* cache = args[1];
    PyObject* loop_spec = (nargs >= 3 && args[2] != Py_None) ? args[2] : nullptr;

    if (!self->slots || self->n_layers <= 0) {
        PyErr_SetString(PyExc_RuntimeError, "BatchDecodeRunner is not initialised");
        return nullptr;
    }

    int B = 0;
    if (!check_mb_ids(ids, self->max_B, &B)) {
        PyErr_Format(PyExc_ValueError, "ids must have shape (B, 1) with 2 <= B <= %d", self->max_B);
        return nullptr;
    }

    int core_start = 0, core_end = 0, num_passes = 1;
    uint64_t mixer_mask = 0;
    bool mixer_is_post = false, mixer_uses_taps = false;
    PyObject *apply_entry_fn = nullptr, *apply_mixer_fn = nullptr, *apply_exit_fn = nullptr;
    if (loop_spec) {
        if (!PyTuple_Check(loop_spec) || PyTuple_GET_SIZE(loop_spec) != 9) {
            PyErr_SetString(PyExc_TypeError, "loop_spec must be a 9-tuple");
            return nullptr;
        }
        if (!parse_int_strict(PyTuple_GET_ITEM(loop_spec, 0), core_start) ||
            !parse_int_strict(PyTuple_GET_ITEM(loop_spec, 1), core_end) ||
            !parse_int_strict(PyTuple_GET_ITEM(loop_spec, 2), num_passes) ||
            !parse_u64_strict(PyTuple_GET_ITEM(loop_spec, 3), mixer_mask) ||
            !parse_bool_strict(PyTuple_GET_ITEM(loop_spec, 4), mixer_is_post) ||
            !parse_bool_strict(PyTuple_GET_ITEM(loop_spec, 5), mixer_uses_taps)) {
            return nullptr;
        }
        apply_entry_fn = PyTuple_GET_ITEM(loop_spec, 6);
        apply_mixer_fn = PyTuple_GET_ITEM(loop_spec, 7);
        apply_exit_fn = PyTuple_GET_ITEM(loop_spec, 8);
        if (core_start < 0 || core_end <= core_start || core_end > self->n_layers || num_passes < 2) {
            PyErr_SetString(PyExc_ValueError, "invalid loop_spec geometry");
            return nullptr;
        }
        Py_ssize_t want_n = static_cast<Py_ssize_t>(self->n_layers + (core_end - core_start) * (num_passes - 1));
        if (!PyList_Check(cache) || PyList_GET_SIZE(cache) != want_n) {
            PyErr_Format(PyExc_ValueError, "looped cache must have length %zd", want_n);
            return nullptr;
        }
    } else {
        if (!PyList_Check(cache) || PyList_GET_SIZE(cache) != self->n_layers) {
            PyErr_SetString(PyExc_ValueError, "cache must be a list of length n_layers");
            return nullptr;
        }
    }

    // 1. Pre-loop flush check if first attention _mb_tail is full (1 sync instead of 10!)
    PyRef fa_c_ref = PyRef::borrow(PyList_GET_ITEM(cache, self->first_attention));
    PyObject* fa_c = fa_c_ref.p;
    bool fa_is_paged = (self->att_paged != nullptr &&
                        reinterpret_cast<PyObject*>(Py_TYPE(fa_c)) != self->cache_list_type &&
                        has_true_attr(fa_c, G.s_is_batch_paged));
    if (!fa_is_paged) {
        PyRef fa_tail(PyObject_GetAttr(fa_c, G.s_mb_tail));
        if (!fa_tail) {
            PyErr_Clear();
        } else if (fa_tail.p != Py_None) {
            Py_ssize_t tlen = 0;
            if (Py_IS_TYPE(fa_tail.p, &BatchKVTailType)) {
                tlen = reinterpret_cast<BatchKVTailObj*>(fa_tail.p)->length;
            } else {
                PyRef tl(PyObject_GetAttr(fa_tail.p, G.s_length));
                if (!tl) return nullptr;
                tlen = PyLong_AsSsize_t(tl.p);
                if (tlen == -1 && PyErr_Occurred()) return nullptr;
            }
            if (tlen >= self->tail_cap) {
                PyObject* fa_args[1] = {cache};
                PyRef fl(PyObject_Vectorcall(self->flush_all_tails, fa_args, 1, nullptr));
                if (!fl) return nullptr;
            }
        }
    }

    // 1b. Prefetch batched PLE n-gram lookups + kv_proj BEFORE Layer 0 (overlapped with Layer 0!)
    std::vector<PyRef> ple_kv(static_cast<size_t>(self->n_layers));
    std::vector<PyRef> ple_nc3(static_cast<size_t>(self->n_layers));
    if (self->n_ple > 0) {
        int ple_limit = loop_spec ? core_start : self->n_layers;
        for (int pi = 0; pi < self->n_ple; ++pi) {
            int li = self->ple_layers[pi];
            if (li >= ple_limit) continue;
            const auto& sl = self->slots[li];
            PyObject* c = PyList_GET_ITEM(cache, li);
            PyRef clist(PyObject_GetAttr(c, G.s_cache));
            if (!clist || !PyList_CheckExact(clist.p)) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "ArraysCache.cache must be a list");
                return nullptr;
            }
            if (PyList_GET_SIZE(clist.p) >= 4 &&
                PyList_GET_ITEM(clist.p, 2) != Py_None &&
                PyList_GET_ITEM(clist.p, 3) != Py_None) {
                PyObject* c2 = PyList_GET_ITEM(clist.p, 2);
                PyObject* c3 = PyList_GET_ITEM(clist.p, 3);
                bool ok_c23 = true;
                if (self->mx_float16) {
                    PyRef dt2(PyObject_GetAttr(c2, G.s_dtype));
                    if (!dt2) { PyErr_Clear(); ok_c23 = false; }
                    else {
                        bool same_dt = is_same_dtype(dt2.p, self->mx_float16);
                        if (PyErr_Occurred()) { PyErr_Clear(); ok_c23 = false; }
                        else if (!same_dt) ok_c23 = false;
                    }
                }
                if (ok_c23) {
                    PyRef s2(PyObject_GetAttr(c2, G.s_shape));
                    PyRef s3(PyObject_GetAttr(c3, G.s_shape));
                    long d0 = 0, d1 = 0, d2 = 0, e0 = 0, e1 = 0;
                    if (!s2 || !PyTuple_CheckExact(s2.p) || PyTuple_GET_SIZE(s2.p) != 3 ||
                        !s3 || !PyTuple_CheckExact(s3.p) || PyTuple_GET_SIZE(s3.p) != 2 ||
                        !parse_long_strict(PyTuple_GET_ITEM(s2.p, 0), d0) ||
                        !parse_long_strict(PyTuple_GET_ITEM(s2.p, 1), d1) ||
                        !parse_long_strict(PyTuple_GET_ITEM(s2.p, 2), d2) ||
                        !parse_long_strict(PyTuple_GET_ITEM(s3.p, 0), e0) ||
                        !parse_long_strict(PyTuple_GET_ITEM(s3.p, 1), e1) ||
                        d0 != B || d1 != 9 || d2 != 8192 || e0 != B || e1 != 2) {
                        PyErr_Clear();
                        ok_c23 = false;
                    }
                }
                if (ok_c23) {
                    PyObject* ek_args[2] = {ids, c3};
                    PyRef ek_out(PyObject_Vectorcall(sl.ple_embed_kv, ek_args, 2, nullptr));
                    if (!ek_out || !tuple_n(ek_out.p, 2, "ple_embed_kv_mb")) return nullptr;
                    ple_kv[li] = PyRef::borrow(PyTuple_GET_ITEM(ek_out.p, 0));
                    ple_nc3[li] = PyRef::borrow(PyTuple_GET_ITEM(ek_out.p, 1));
                }
            }
        }
    }

    // 2. Embed + reshape (1, B, -1) + tile (1, 1, hc)
    PyRef h;
    {
        PyObject* e_args[1] = {ids};
        PyRef emb(PyObject_Vectorcall(self->embed_tokens, e_args, 1, nullptr));
        if (!emb) return nullptr;
        PyObject* r_args[2] = {emb.p, G.shape_1_B_m1[B]};
        PyRef emb_r(PyObject_Vectorcall(self->reshape_fn, r_args, 2, nullptr));
        if (!emb_r) return nullptr;
        PyObject* t_args[2] = {emb_r.p, self->tile_reps};
        h.reset(PyObject_Vectorcall(self->tile_fn, t_args, 2, nullptr));
        if (!h) return nullptr;
    }
    PyRef px, pinj;

    // 3. Shared batch metadata (zero GPU sync via _mb_py_meta cache on kv0, or direct on BatchPagedCacheList)
    BatchStepCtx ctx;
    ctx.B = B;
    PyRef fa_caches;
    PyObject *kv0 = nullptr, *idx0 = nullptr;
    PyRef off_b;
    PyRef new_meta;
    const auto& fa_sl = self->slots[self->first_attention];

    if (fa_is_paged) {
        off_b.reset(PyObject_GetAttr(fa_c, G.s_offset));
        if (!off_b) return nullptr;
        ctx.off_b = off_b.p;
        PyRef kvl_obj(PyObject_GetAttr(fa_c, G.s__kv_lens_list));
        if (!kvl_obj || !PyList_Check(kvl_obj.p) || PyList_GET_SIZE(kvl_obj.p) != B) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "BatchPagedCacheList._kv_lens_list must be a list of length B");
            return nullptr;
        }
        int64_t max_new_off = 0;
        for (int bi = 0; bi < B; ++bi) {
            long v = 0;
            if (!parse_long_strict(PyList_GET_ITEM(kvl_obj.p, bi), v)) return nullptr;
            ctx.off_c[bi] = static_cast<int32_t>(v);
            int64_t nv = static_cast<int64_t>(v) + 1;
            if (bi == 0 || nv > max_new_off) max_new_off = nv;
        }
        ctx.use_sparse = fa_sl.sparse_attention && (max_new_off > fa_sl.token_budget);
    } else {
        fa_caches.reset(PyObject_GetAttr(fa_c, G.s_caches));
        if (!fa_caches || !seq_get2(fa_caches.p, &kv0, &idx0)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "CacheList.caches must have >= 2 entries");
            return nullptr;
        }
        off_b.reset(PyObject_GetAttr(kv0, G.s_offset));
        if (!off_b) return nullptr;
        PyRef idx_now_obj(PyObject_GetAttr(kv0, G.s__idx));
        if (!idx_now_obj) return nullptr;
        PyRef lp_arr(PyObject_GetAttr(kv0, G.s_left_padding));
        if (!lp_arr) return nullptr;
        Py_ssize_t idx_now = 0;
        if (!parse_ssize_strict(idx_now_obj.p, idx_now)) return nullptr;

        ctx.off_b = off_b.p;

        bool meta_hit = false;
        PyRef meta_py(PyObject_GetAttr(kv0, G.s_mb_py_meta));
        if (!meta_py) {
            PyErr_Clear();
        } else if (meta_py.p != Py_None && PyTuple_Check(meta_py.p) && PyTuple_GET_SIZE(meta_py.p) == 5) {
            long m_B = 0;
            Py_ssize_t m_idx = 0;
            if (parse_long_strict(PyTuple_GET_ITEM(meta_py.p, 0), m_B) &&
                parse_ssize_strict(PyTuple_GET_ITEM(meta_py.p, 1), m_idx)) {
                PyObject* m_off = PyTuple_GET_ITEM(meta_py.p, 2);
                PyObject* m_lp = PyTuple_GET_ITEM(meta_py.p, 3);
                PyObject* m_lp_arr = PyTuple_GET_ITEM(meta_py.p, 4);
                if (m_B == B && m_lp_arr == lp_arr.p &&
                    PyList_Check(m_off) && PyList_GET_SIZE(m_off) == B &&
                    PyList_Check(m_lp) && PyList_GET_SIZE(m_lp) == B) {
                    if (m_idx == idx_now) {
                        for (int bi = 0; bi < B; ++bi) {
                            long v = 0;
                            if (!parse_long_strict(PyList_GET_ITEM(m_off, bi), v)) return nullptr;
                            ctx.off_c[bi] = static_cast<int32_t>(v);
                        }
                        ctx.off_list_py = PyRef::borrow(m_off);
                        ctx.lp_list_py = PyRef::borrow(m_lp);
                        meta_hit = true;
                    } else if (m_idx + 1 == idx_now) {
                        PyRef ol(PyList_New(B));
                        if (!ol) return nullptr;
                        for (int bi = 0; bi < B; ++bi) {
                            long v = 0;
                            if (!parse_long_strict(PyList_GET_ITEM(m_off, bi), v)) return nullptr;
                            long nv = v + 1;
                            ctx.off_c[bi] = static_cast<int32_t>(nv);
                            PyObject* num = PyLong_FromLong(nv);
                            if (!num) return nullptr;
                            PyList_SET_ITEM(ol.p, bi, num);
                        }
                        ctx.off_list_py = std::move(ol);
                        ctx.lp_list_py = PyRef::borrow(m_lp);
                        meta_hit = true;
                    }
                }
            } else {
                PyErr_Clear();
            }
        }
        if (!meta_hit) {
            PyRef raw_off(PyObject_CallMethodNoArgs(off_b.p, G.s_tolist));
            if (!raw_off) return nullptr;
            PyRef raw_lp(PyObject_CallMethodNoArgs(lp_arr.p, G.s_tolist));
            if (!raw_lp) return nullptr;
            PyObject* ol_raw = nullptr;
            PyObject* lpl_raw = nullptr;
            int32_t lp_tmp[MB_MAX_B];
            if (!parse_i32_seq_and_list(raw_off.p, ctx.off_c, B, nullptr, &ol_raw, "offset")) return nullptr;
            ctx.off_list_py.reset(ol_raw);
            if (!parse_i32_seq_and_list(raw_lp.p, lp_tmp, B, nullptr, &lpl_raw, "left_padding")) return nullptr;
            ctx.lp_list_py.reset(lpl_raw);
        }

        ctx.kv_len_list_py.reset(PyList_New(B));
        if (!ctx.kv_len_list_py) return nullptr;
        int64_t max_new_off = static_cast<int64_t>(ctx.off_c[0]) + 1;
        for (int bi = 0; bi < B; ++bi) {
            int64_t nv = static_cast<int64_t>(ctx.off_c[bi]) + 1;
            if (nv > max_new_off) max_new_off = nv;
            PyObject* num = PyLong_FromLongLong(nv);
            if (!num) return nullptr;
            PyList_SET_ITEM(ctx.kv_len_list_py.p, bi, num);
        }

        PyObject* next_idx_py = ctx.get_idx_py(idx_now + 1);
        if (!next_idx_py) return nullptr;
        new_meta.reset(PyTuple_Pack(5, G.py_int[B], next_idx_py, ctx.kv_len_list_py.p, ctx.lp_list_py.p, lp_arr.p));
        if (!new_meta) return nullptr;

        ctx.use_sparse = fa_sl.sparse_attention && (max_new_off > fa_sl.token_budget);

        ctx.new_off_arr.reset(PyNumber_Add(off_b.p, G.py_one));
        if (!ctx.new_off_arr) return nullptr;
        {
            PyRef dt(PyObject_GetAttr(ctx.new_off_arr.p, G.s_dtype));
            if (!dt) return nullptr;
            bool same = is_same_dtype(dt.p, self->mx_int32);
            if (PyErr_Occurred()) return nullptr;
            if (!same) {
                PyRef as_fn(PyObject_GetAttr(ctx.new_off_arr.p, G.s_astype));
                if (!as_fn) return nullptr;
                PyObject* aa[1] = {self->mx_int32};
                ctx.new_off_arr.reset(PyObject_Vectorcall(as_fn.p, aa, 1, nullptr));
                if (!ctx.new_off_arr) return nullptr;
            }
        }
        {
            PyRef dt(PyObject_GetAttr(lp_arr.p, G.s_dtype));
            if (!dt) return nullptr;
            bool same = is_same_dtype(dt.p, self->mx_int32);
            if (PyErr_Occurred()) return nullptr;
            if (same) {
                ctx.lp_arr_i32 = PyRef::borrow(lp_arr.p);
            } else {
                PyRef as_fn(PyObject_GetAttr(lp_arr.p, G.s_astype));
                if (!as_fn) return nullptr;
                PyObject* aa[1] = {self->mx_int32};
                ctx.lp_arr_i32.reset(PyObject_Vectorcall(as_fn.p, aa, 1, nullptr));
                if (!ctx.lp_arr_i32) return nullptr;
            }
        }
    }

    // 4. Layer loop (standard T=1 OR recurrent-depth T>=2)
    if (!loop_spec) {
        for (int li = 0; li < self->n_layers; ++li) {
            if (!run_mb_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj, ple_kv, ple_nc3, ctx, true)) {
                return nullptr;
            }
        }
    } else {
        for (int li = 0; li < core_start; ++li) {
            if (!run_mb_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj, ple_kv, ple_nc3, ctx, true)) {
                return nullptr;
            }
        }
        if (!mb_flush_delayed_hc(self, h, px, pinj)) return nullptr;
        PyRef anchor = PyRef::borrow(h.p);

        std::vector<PyRef> taps_prev(mixer_uses_taps ? static_cast<size_t>(self->n_layers) : 0);
        for (int li = core_start; li < core_end; ++li) {
            bool is_tap = mixer_uses_taps && (li < 64) && (((mixer_mask >> li) & 1ULL) != 0ULL);
            if (is_tap && !mixer_is_post) {
                if (!mb_flush_delayed_hc(self, h, px, pinj)) return nullptr;
                taps_prev[li] = PyRef::borrow(h.p);
            }
            if (!run_mb_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj, ple_kv, ple_nc3, ctx, false)) {
                return nullptr;
            }
            if (is_tap && mixer_is_post) {
                if (!mb_flush_delayed_hc(self, h, px, pinj)) return nullptr;
                taps_prev[li] = PyRef::borrow(h.p);
            }
        }
        if (!mb_flush_delayed_hc(self, h, px, pinj)) return nullptr;
        PyRef s_first = PyRef::borrow(h.p);
        PyRef s_prev = PyRef::borrow(h.p);
        PyRef s_penult = PyRef::borrow(h.p);

        int core_len = core_end - core_start;
        for (int p = 1; p < num_passes; ++p) {
            PyRef p_py(PyLong_FromLong(p));
            if (!p_py) return nullptr;
            PyObject* en_args[3] = {p_py.p, anchor.p, s_prev.p};
            h.reset(PyObject_Vectorcall(apply_entry_fn, en_args, 3, nullptr));
            if (!h) return nullptr;
            px.reset();
            pinj.reset();

            std::vector<PyRef> taps_cur(mixer_uses_taps ? static_cast<size_t>(self->n_layers) : 0);
            int base_slot = self->n_layers + (p - 1) * core_len;
            for (int li = core_start; li < core_end; ++li) {
                bool is_mx = (li < 64) && (((mixer_mask >> li) & 1ULL) != 0ULL);
                if (is_mx && !mixer_is_post) {
                    if (!mb_flush_delayed_hc(self, h, px, pinj)) return nullptr;
                    if (mixer_uses_taps) taps_cur[li] = PyRef::borrow(h.p);
                    PyRef li_py(PyLong_FromLong(li));
                    if (!li_py) return nullptr;
                    PyObject* m_src = mixer_uses_taps ? taps_prev[li].p : s_prev.p;
                    if (!m_src) {
                        PyErr_SetString(PyExc_RuntimeError, "missing mixer tap state");
                        return nullptr;
                    }
                    PyObject* mx_args[4] = {p_py.p, li_py.p, h.p, m_src};
                    h.reset(PyObject_Vectorcall(apply_mixer_fn, mx_args, 4, nullptr));
                    if (!h) return nullptr;
                }
                PyObject* c_pass = PyList_GET_ITEM(cache, base_slot + (li - core_start));
                if (!run_mb_layer(self, li, c_pass, ids, h, px, pinj, ple_kv, ple_nc3, ctx, false)) {
                    return nullptr;
                }
                if (is_mx && mixer_is_post) {
                    if (!mb_flush_delayed_hc(self, h, px, pinj)) return nullptr;
                    if (mixer_uses_taps) taps_cur[li] = PyRef::borrow(h.p);
                    PyRef li_py(PyLong_FromLong(li));
                    if (!li_py) return nullptr;
                    PyObject* m_src = mixer_uses_taps ? taps_prev[li].p : s_prev.p;
                    if (!m_src) {
                        PyErr_SetString(PyExc_RuntimeError, "missing mixer tap state");
                        return nullptr;
                    }
                    PyObject* mx_args[4] = {p_py.p, li_py.p, h.p, m_src};
                    h.reset(PyObject_Vectorcall(apply_mixer_fn, mx_args, 4, nullptr));
                    if (!h) return nullptr;
                }
            }
            if (!mb_flush_delayed_hc(self, h, px, pinj)) return nullptr;
            s_penult = std::move(s_prev);
            s_prev = PyRef::borrow(h.p);
            if (mixer_uses_taps) taps_prev = std::move(taps_cur);
        }

        {
            PyObject* ex_args[3] = {s_prev.p, s_first.p, s_penult.p};
            h.reset(PyObject_Vectorcall(apply_exit_fn, ex_args, 3, nullptr));
            if (!h) return nullptr;
            px.reset();
            pinj.reset();
        }

        for (int li = core_end; li < self->n_layers; ++li) {
            if (!run_mb_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj, ple_kv, ple_nc3, ctx, false)) {
                return nullptr;
            }
        }
    }

    // Commit _mb_py_meta only after all layers succeed (prevents stale metadata on mid-step errors).
    if (!fa_is_paged && kv0 != nullptr) {
        if (PyObject_SetAttr(kv0, G.s_mb_py_meta, new_meta.p) < 0) return nullptr;
    }

    // 5. Final delayed inject + hyper_connection_mixer + reshape (B, 1, -1)
    if (px && pinj) {
        if (self->final_mb_inj) {
            PyObject* fin_args[3] = {h.p, px.p, pinj.p};
            return PyObject_Vectorcall(self->final_mb_inj, fin_args, 3, nullptr);
        }
        PyObject* ij_args[3] = {h.p, px.p, pinj.p};
        h.reset(PyObject_Vectorcall(self->l_inject, ij_args, 3, nullptr));
        if (!h) return nullptr;
    } else if (px && !pinj && self->final_mb_ss) {
        PyObject* fin_args[2] = {h.p, px.p};
        return PyObject_Vectorcall(self->final_mb_ss, fin_args, 2, nullptr);
    } else if (self->final_mb_noinj) {
        PyObject* fin_args[1] = {h.p};
        return PyObject_Vectorcall(self->final_mb_noinj, fin_args, 1, nullptr);
    }
    PyObject* hm_args[1] = {h.p};
    PyRef out_h(PyObject_Vectorcall(self->hc_mixer, hm_args, 1, nullptr));
    if (!out_h) return nullptr;
    PyObject* r_args[2] = {out_h.p, G.shape_B_1_m1[B]};
    return PyObject_Vectorcall(self->reshape_fn, r_args, 2, nullptr);
}

static PyMethodDef mb_runner_methods[] = {
    {"ready", as_pycfunc(mb_runner_ready), METH_FASTCALL, "Fast C-level supported_mb check (B=2..16, S=1)."},
    {"ready_looped", as_pycfunc(mb_runner_ready_looped), METH_FASTCALL, "Fast C-level supported_mb check for looped extra-pass caches."},
    {"forward", as_pycfunc(mb_runner_forward), METH_FASTCALL, "Native C++ 40-layer B=2..16 S=1 batch decode forward (optional looped core)."},
    {nullptr, nullptr, 0, nullptr},
};

static PyTypeObject BatchDecodeRunnerType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "_qwen4_native.BatchDecodeRunner",
    .tp_basicsize = sizeof(BatchDecodeRunnerObj),
    .tp_dealloc = reinterpret_cast<destructor>(mb_runner_dealloc),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_doc = "Native C++ 40-layer B=2..16 S=1 batch decode orchestrator using flat BatchLayerSlot table + PyObject_Vectorcall.",
    .tp_traverse = reinterpret_cast<traverseproc>(mb_runner_traverse),
    .tp_clear = reinterpret_cast<inquiry>(mb_runner_clear),
    .tp_methods = mb_runner_methods,
    .tp_init = reinterpret_cast<initproc>(mb_runner_init),
    .tp_new = PyType_GenericNew,
};

// =========================================================================
// 6. ARM64 NEON Byte-Plane Bitshuffle + Apple Compression (LZFSE/LZ4)
//    Zero-copy PEP 3118 KV-cache & state compression/decompression across GCD P-cores:
//    - flags == 1 (float16): NEON vuzpq_u8 splits [lo mantissa | hi exp+sign]; raw lo +
//      Apple LZFSE hi-plane (~1.17-1.4x lossless, L2-aligned 256/512 KiB chunks).
//    - flags == 2 (float32): NEON vld4q_u8 splits [b0 | b1 | b2 | b3]; raw b0..b2 +
//      Apple LZFSE b3 (sign+exp) (~1.16-1.17x 0-bit lossless, ~5 GB/s enc, ~50 GB/s dec).
//    - flags == 0 (legacy/generic): chunked Apple LZ4.
// =========================================================================

static inline void neon_shuffle_fp16(const uint8_t* __restrict src, uint8_t* __restrict dst_lo,
                                     uint8_t* __restrict dst_hi, size_t n_half) {
    size_t i = 0;
    for (; i + 16 <= n_half; i += 16) {
        uint8x16_t a = vld1q_u8(src + i * 2);
        uint8x16_t b = vld1q_u8(src + i * 2 + 16);
        uint8x16x2_t uz = vuzpq_u8(a, b);
        vst1q_u8(dst_lo + i, uz.val[0]);
        vst1q_u8(dst_hi + i, uz.val[1]);
    }
    for (; i < n_half; ++i) {
        dst_lo[i] = src[i * 2];
        dst_hi[i] = src[i * 2 + 1];
    }
}

static inline void neon_unshuffle_fp16(const uint8_t* __restrict src_lo, const uint8_t* __restrict src_hi,
                                       uint8_t* __restrict dst, size_t n_half) {
    size_t i = 0;
    for (; i + 16 <= n_half; i += 16) {
        uint8x16_t lo = vld1q_u8(src_lo + i);
        uint8x16_t hi = vld1q_u8(src_hi + i);
        uint8x16x2_t zp = vzipq_u8(lo, hi);
        vst1q_u8(dst + i * 2, zp.val[0]);
        vst1q_u8(dst + i * 2 + 16, zp.val[1]);
    }
    for (; i < n_half; ++i) {
        dst[i * 2] = src_lo[i];
        dst[i * 2 + 1] = src_hi[i];
    }
}

static inline void neon_shuffle_fp32(
    const uint8_t* __restrict src,
    uint8_t* __restrict dst_b0, uint8_t* __restrict dst_b1,
    uint8_t* __restrict dst_b2, uint8_t* __restrict dst_b3,
    size_t n_f32
) {
    size_t i = 0;
    for (; i + 16 <= n_f32; i += 16) {
        uint8x16x4_t v = vld4q_u8(src + i * 4);
        vst1q_u8(dst_b0 + i, v.val[0]);
        vst1q_u8(dst_b1 + i, v.val[1]);
        vst1q_u8(dst_b2 + i, v.val[2]);
        vst1q_u8(dst_b3 + i, v.val[3]);
    }
    for (; i < n_f32; ++i) {
        dst_b0[i] = src[i * 4 + 0];
        dst_b1[i] = src[i * 4 + 1];
        dst_b2[i] = src[i * 4 + 2];
        dst_b3[i] = src[i * 4 + 3];
    }
}

static inline void neon_unshuffle_fp32(
    const uint8_t* __restrict src_b0, const uint8_t* __restrict src_b1,
    const uint8_t* __restrict src_b2, const uint8_t* __restrict src_b3,
    uint8_t* __restrict dst,
    size_t n_f32
) {
    size_t i = 0;
    for (; i + 16 <= n_f32; i += 16) {
        uint8x16x4_t v;
        v.val[0] = vld1q_u8(src_b0 + i);
        v.val[1] = vld1q_u8(src_b1 + i);
        v.val[2] = vld1q_u8(src_b2 + i);
        v.val[3] = vld1q_u8(src_b3 + i);
        vst4q_u8(dst + i * 4, v);
    }
    for (; i < n_f32; ++i) {
        dst[i * 4 + 0] = src_b0[i];
        dst[i * 4 + 1] = src_b1[i];
        dst[i * 4 + 2] = src_b2[i];
        dst[i * 4 + 3] = src_b3[i];
    }
}

struct Q4KVHeader {
    uint32_t magic;       // 'Q4KV' = 0x564B3451
    uint32_t flags;       // 0 = LZ4, 1 = FP16 2-plane LZFSE, 2 = FP32 4-plane b3-LZFSE
    uint64_t raw_bytes;
    uint32_t chunk_bytes;
    uint32_t n_chunks;
};
static constexpr uint32_t Q4KV_MAGIC = 0x564B3451u;
static constexpr uint32_t Q4KV_RAW_FLAG = 0x80000000u;
static constexpr uint32_t Q4KV_FLAG_LZ4 = 0u;
static constexpr uint32_t Q4KV_FLAG_FP16_2PLANE_LZFSE = 1u;
static constexpr uint32_t Q4KV_FLAG_FP32_4PLANE_LZFSE = 2u;

static inline size_t q4kv_worker_count(size_t n_chunks) {
    if (n_chunks <= 1) return n_chunks;
    static const size_t max_w = []() -> size_t {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu < 1) return 8;
        if (ncpu > 32) return 32;
        return static_cast<size_t>(ncpu);
    }();
    return std::min(n_chunks, max_w);
}

static PyObject* py_neon_kv_compress(PyObject*, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    Py_ssize_t nkw = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
    if (nargs < 1 || nargs > 3 || nargs + nkw > 3) {
        PyErr_SetString(PyExc_TypeError, "neon_kv_compress(buf, is_fp16=True, is_fp32=None)");
        return nullptr;
    }
    PyObject* buf_obj = args[0];
    PyObject* fp16_obj = (nargs >= 2) ? args[1] : nullptr;
    PyObject* fp32_obj = (nargs >= 3) ? args[2] : nullptr;
    for (Py_ssize_t k = 0; k < nkw; ++k) {
        PyObject* kw = PyTuple_GET_ITEM(kwnames, k);
        PyObject* val = args[nargs + k];
        if (PyUnicode_CompareWithASCIIString(kw, "is_fp16") == 0) {
            if (fp16_obj != nullptr) {
                PyErr_SetString(PyExc_TypeError, "neon_kv_compress() got multiple values for argument 'is_fp16'");
                return nullptr;
            }
            fp16_obj = val;
        } else if (PyUnicode_CompareWithASCIIString(kw, "is_fp32") == 0) {
            if (fp32_obj != nullptr) {
                PyErr_SetString(PyExc_TypeError, "neon_kv_compress() got multiple values for argument 'is_fp32'");
                return nullptr;
            }
            fp32_obj = val;
        } else {
            PyErr_Format(PyExc_TypeError, "neon_kv_compress() got an unexpected keyword argument '%U'", kw);
            return nullptr;
        }
    }

    int is_fp32_mode = -1;  // -1 = auto (None/omitted), 0 = False, 1 = True
    if (fp32_obj != nullptr && fp32_obj != Py_None) {
        int v = PyObject_IsTrue(fp32_obj);
        if (v < 0) return nullptr;
        is_fp32_mode = v ? 1 : 0;
    }
    int is_fp16 = (fp16_obj != nullptr) ? PyObject_IsTrue(fp16_obj) : (is_fp32_mode == 1 ? 0 : 1);
    if (is_fp16 < 0) return nullptr;
    if (fp16_obj != nullptr && is_fp16 == 1 && is_fp32_mode == 1) {
        PyErr_SetString(PyExc_ValueError, "neon_kv_compress: is_fp16=True and is_fp32=True are mutually exclusive");
        return nullptr;
    }

    PyBufferGuard guard;
    if (guard.acquire(buf_obj, PyBUF_STRIDES | PyBUF_ND | PyBUF_FORMAT) < 0) return nullptr;
    if (!PyBuffer_IsContiguous(&guard.view, 'C')) {
        PyErr_SetString(PyExc_ValueError, "neon_kv_compress requires a C-contiguous buffer");
        return nullptr;
    }
    const uint8_t* src = static_cast<const uint8_t*>(guard.view.buf);
    const size_t raw_bytes = static_cast<size_t>(guard.view.len);
    const bool use_fp16 = (is_fp16 != 0) && (raw_bytes >= 65536u) && ((raw_bytes & 1u) == 0u);
    const bool auto_fp32 = (guard.view.itemsize == 4) ||
                           (guard.view.format != nullptr &&
                            (guard.view.format[0] == 'f' ||
                             (guard.view.format[0] == '<' && guard.view.format[1] == 'f')));
    const bool want_fp32 = (is_fp16 == 0) && ((is_fp32_mode == 1) || (is_fp32_mode < 0 && auto_fp32));
    const bool use_fp32 = want_fp32 && (raw_bytes >= 65536u) && ((raw_bytes & 3u) == 0u);
    const uint32_t codec_flags = use_fp16 ? Q4KV_FLAG_FP16_2PLANE_LZFSE
                                          : (use_fp32 ? Q4KV_FLAG_FP32_4PLANE_LZFSE : Q4KV_FLAG_LZ4);
    // Adaptive L2-aligned chunking (both 256 KiB and 512 KiB are multiples of 64 bytes).
    const size_t chunk_bytes = (raw_bytes < (32u << 20)) ? (256u << 10) : (512u << 10);
    const size_t n_chunks = raw_bytes ? ((raw_bytes - 1u) / chunk_bytes + 1u) : 0u;
    if (n_chunks > UINT32_MAX) {
        PyErr_SetString(PyExc_OverflowError, "buffer too large for Q4KV format");
        return nullptr;
    }

    std::vector<std::vector<uint8_t>> payloads;
    std::vector<uint32_t> meta_sz;
    try {
        payloads.resize(n_chunks);
        meta_sz.assign(n_chunks, 0u);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }

    std::atomic<int> err_flag(0);
    Py_BEGIN_ALLOW_THREADS
    if (n_chunks > 0) {
        auto* pl = payloads.data();
        auto* ms = meta_sz.data();
        auto* p_err = &err_flag;
        const size_t max_chunk_len = std::min(chunk_bytes, raw_bytes);
        const compression_algorithm alg = (codec_flags == Q4KV_FLAG_LZ4) ? COMPRESSION_LZ4 : COMPRESSION_LZFSE;
        const size_t scratch_sz = compression_encode_scratch_buffer_size(alg);
        const size_t plane_sz = (codec_flags == Q4KV_FLAG_FP16_2PLANE_LZFSE)
                                    ? (max_chunk_len / 2u)
                                    : ((codec_flags == Q4KV_FLAG_FP32_4PLANE_LZFSE) ? (max_chunk_len / 4u) : 0u);
        std::atomic<size_t> next_chunk(0);
        auto* p_next = &next_chunk;
        const size_t n_workers = q4kv_worker_count(n_chunks);
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply(n_workers, q, ^(size_t /*w*/) {
            try {
                std::vector<uint8_t> scratch(scratch_sz);
                std::vector<uint8_t> plane_buf(plane_sz);
                void* scratch_ptr = scratch.empty() ? nullptr : static_cast<void*>(scratch.data());
                for (;;) {
                    if (p_err->load(std::memory_order_relaxed) != 0) break;
                    size_t c = p_next->fetch_add(1, std::memory_order_relaxed);
                    if (c >= n_chunks) break;
                    size_t off = c * chunk_bytes;
                    size_t len = (off + chunk_bytes <= raw_bytes) ? chunk_bytes : (raw_bytes - off);
                    if (codec_flags == Q4KV_FLAG_FP16_2PLANE_LZFSE) {
                        size_t hlen = len / 2u;
                        pl[c].resize(len);
                        neon_shuffle_fp16(src + off, pl[c].data(), plane_buf.data(), hlen);
                        size_t csz = compression_encode_buffer(
                            pl[c].data() + hlen, hlen, plane_buf.data(), hlen, scratch_ptr, COMPRESSION_LZFSE);
                        if (csz > 0 && csz < hlen) {
                            pl[c].resize(hlen + csz);
                            ms[c] = static_cast<uint32_t>(hlen + csz);
                        } else {
                            std::memcpy(pl[c].data(), src + off, len);
                            ms[c] = Q4KV_RAW_FLAG | static_cast<uint32_t>(len);
                        }
                    } else if (codec_flags == Q4KV_FLAG_FP32_4PLANE_LZFSE) {
                        size_t qlen = len / 4u;
                        size_t raw3 = qlen * 3u;
                        pl[c].resize(len);
                        neon_shuffle_fp32(
                            src + off,
                            pl[c].data(),
                            pl[c].data() + qlen,
                            pl[c].data() + 2u * qlen,
                            plane_buf.data(),
                            qlen);
                        size_t csz = compression_encode_buffer(
                            pl[c].data() + raw3, qlen, plane_buf.data(), qlen, scratch_ptr, COMPRESSION_LZFSE);
                        if (csz > 0 && csz < qlen) {
                            pl[c].resize(raw3 + csz);
                            ms[c] = static_cast<uint32_t>(raw3 + csz);
                        } else {
                            std::memcpy(pl[c].data(), src + off, len);
                            ms[c] = Q4KV_RAW_FLAG | static_cast<uint32_t>(len);
                        }
                    } else {
                        pl[c].resize(len);
                        size_t csz = compression_encode_buffer(
                            pl[c].data(), len, src + off, len, scratch_ptr, COMPRESSION_LZ4);
                        if (csz > 0 && csz < len) {
                            pl[c].resize(csz);
                            ms[c] = static_cast<uint32_t>(csz);
                        } else {
                            std::memcpy(pl[c].data(), src + off, len);
                            ms[c] = Q4KV_RAW_FLAG | static_cast<uint32_t>(len);
                        }
                    }
                }
            } catch (const std::bad_alloc&) {
                p_err->store(2, std::memory_order_relaxed);
            } catch (...) {
                p_err->store(1, std::memory_order_relaxed);
            }
        });
    }
    Py_END_ALLOW_THREADS
    guard.release();

    int err = err_flag.load();
    if (err == 2) return PyErr_NoMemory();
    if (err != 0) {
        PyErr_SetString(PyExc_RuntimeError, "Q4KV compression failed");
        return nullptr;
    }

    const size_t hdr_bytes = sizeof(Q4KVHeader) + n_chunks * sizeof(uint32_t);
    std::vector<size_t> woffs;
    size_t total_payload = 0;
    try {
        woffs.resize(n_chunks);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
    for (size_t c = 0; c < n_chunks; ++c) {
        woffs[c] = hdr_bytes + total_payload;
        total_payload += payloads[c].size();
    }
    if (total_payload > static_cast<size_t>(PY_SSIZE_T_MAX) - hdr_bytes) {
        return PyErr_NoMemory();
    }
    PyObject* out_obj = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(hdr_bytes + total_payload));
    if (!out_obj) return nullptr;
    uint8_t* dst = reinterpret_cast<uint8_t*>(PyBytes_AS_STRING(out_obj));
    Q4KVHeader hdr{
        Q4KV_MAGIC,
        codec_flags,
        static_cast<uint64_t>(raw_bytes),
        static_cast<uint32_t>(chunk_bytes),
        static_cast<uint32_t>(n_chunks),
    };
    std::memcpy(dst, &hdr, sizeof(hdr));
    if (n_chunks > 0) {
        std::memcpy(dst + sizeof(hdr), meta_sz.data(), n_chunks * sizeof(uint32_t));
        Py_BEGIN_ALLOW_THREADS
        if (n_chunks >= 8 && total_payload >= (1u << 20)) {
            const auto* pl = payloads.data();
            const auto* wo = woffs.data();
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            dispatch_apply(n_chunks, q, ^(size_t c) {
                if (!pl[c].empty()) {
                    std::memcpy(dst + wo[c], pl[c].data(), pl[c].size());
                }
            });
        } else {
            for (size_t c = 0; c < n_chunks; ++c) {
                if (!payloads[c].empty()) {
                    std::memcpy(dst + woffs[c], payloads[c].data(), payloads[c].size());
                }
            }
        }
        payloads.clear();
        Py_END_ALLOW_THREADS
    }
    return out_obj;
}

static PyObject* py_neon_kv_decompress(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) {
        PyErr_SetString(PyExc_TypeError, "neon_kv_decompress(buf)");
        return nullptr;
    }
    PyBufferGuard guard;
    if (guard.acquire(args[0], PyBUF_STRIDES | PyBUF_ND) < 0) return nullptr;
    if (!PyBuffer_IsContiguous(&guard.view, 'C') || static_cast<size_t>(guard.view.len) < sizeof(Q4KVHeader)) {
        PyErr_SetString(PyExc_ValueError, "invalid Q4KV compressed buffer");
        return nullptr;
    }
    const uint8_t* src = static_cast<const uint8_t*>(guard.view.buf);
    const size_t src_len = static_cast<size_t>(guard.view.len);
    Q4KVHeader hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != Q4KV_MAGIC || hdr.flags > Q4KV_FLAG_FP32_4PLANE_LZFSE ||
        hdr.chunk_bytes == 0 || hdr.chunk_bytes > (64u << 20)) {
        PyErr_SetString(PyExc_ValueError, "bad Q4KV header magic, flags, or chunk size");
        return nullptr;
    }
    const uint32_t codec_flags = hdr.flags;
    if (codec_flags == Q4KV_FLAG_FP16_2PLANE_LZFSE && ((hdr.raw_bytes & 1u) != 0 || (hdr.chunk_bytes & 1u) != 0)) {
        PyErr_SetString(PyExc_ValueError, "Q4KV fp16 stream requires even raw_bytes and chunk_bytes");
        return nullptr;
    }
    if (codec_flags == Q4KV_FLAG_FP32_4PLANE_LZFSE && ((hdr.raw_bytes & 3u) != 0 || (hdr.chunk_bytes & 3u) != 0)) {
        PyErr_SetString(PyExc_ValueError, "Q4KV fp32 stream requires 4-byte aligned raw_bytes and chunk_bytes");
        return nullptr;
    }
    if (hdr.raw_bytes > static_cast<uint64_t>(PY_SSIZE_T_MAX)) {
        PyErr_SetString(PyExc_ValueError, "corrupt Q4KV raw_bytes");
        return nullptr;
    }
    const uint64_t expect_chunks = hdr.raw_bytes ? ((hdr.raw_bytes - 1u) / hdr.chunk_bytes + 1u) : 0u;
    const size_t n_chunks = hdr.n_chunks;
    if (static_cast<uint64_t>(n_chunks) != expect_chunks ||
        n_chunks > (src_len - sizeof(Q4KVHeader)) / sizeof(uint32_t)) {
        PyErr_SetString(PyExc_ValueError, "corrupt Q4KV chunk table");
        return nullptr;
    }
    const size_t hdr_bytes = sizeof(Q4KVHeader) + n_chunks * sizeof(uint32_t);

    std::vector<uint32_t> meta_sz;
    std::vector<size_t> c_offs;
    try {
        meta_sz.resize(n_chunks);
        c_offs.resize(n_chunks);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
    if (n_chunks > 0) std::memcpy(meta_sz.data(), src + sizeof(hdr), n_chunks * sizeof(uint32_t));
    const size_t cb = hdr.chunk_bytes;
    const size_t rb = static_cast<size_t>(hdr.raw_bytes);
    size_t pos = hdr_bytes;
    for (size_t c = 0; c < n_chunks; ++c) {
        size_t off = c * cb;
        size_t len = (off + cb <= rb) ? cb : (rb - off);
        uint32_t m = meta_sz[c];
        uint32_t sz = m & ~Q4KV_RAW_FLAG;
        c_offs[c] = pos;
        if (sz > src_len - pos) {
            PyErr_SetString(PyExc_ValueError, "truncated Q4KV chunk payload");
            return nullptr;
        }
        if (m & Q4KV_RAW_FLAG) {
            if (sz != len) {
                PyErr_SetString(PyExc_ValueError, "corrupt Q4KV raw chunk size");
                return nullptr;
            }
        } else if (codec_flags == Q4KV_FLAG_FP16_2PLANE_LZFSE) {
            if (sz <= len / 2u) {
                PyErr_SetString(PyExc_ValueError, "corrupt Q4KV fp16 chunk size");
                return nullptr;
            }
        } else if (codec_flags == Q4KV_FLAG_FP32_4PLANE_LZFSE) {
            if (sz <= (len / 4u) * 3u) {
                PyErr_SetString(PyExc_ValueError, "corrupt Q4KV fp32 chunk size");
                return nullptr;
            }
        } else if (len > 0 && sz == 0) {
            PyErr_SetString(PyExc_ValueError, "corrupt Q4KV lz4 chunk size");
            return nullptr;
        }
        pos += sz;
    }
    if (pos != src_len) {
        PyErr_SetString(PyExc_ValueError, "trailing bytes in Q4KV compressed buffer");
        return nullptr;
    }

    PyObject* out_obj = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(hdr.raw_bytes));
    if (!out_obj) return nullptr;
    uint8_t* dst = reinterpret_cast<uint8_t*>(PyBytes_AS_STRING(out_obj));
    std::atomic<int> err_flag(0);

    Py_BEGIN_ALLOW_THREADS
    if (n_chunks > 0) {
        const auto* ms = meta_sz.data();
        const auto* co = c_offs.data();
        auto* p_err = &err_flag;
        const size_t max_chunk_len = std::min(cb, rb);
        const compression_algorithm alg = (codec_flags == Q4KV_FLAG_LZ4) ? COMPRESSION_LZ4 : COMPRESSION_LZFSE;
        const size_t scratch_sz = compression_decode_scratch_buffer_size(alg);
        const size_t plane_sz = (codec_flags == Q4KV_FLAG_FP16_2PLANE_LZFSE)
                                    ? (max_chunk_len / 2u + 1u)
                                    : ((codec_flags == Q4KV_FLAG_FP32_4PLANE_LZFSE)
                                           ? (max_chunk_len / 4u + 1u)
                                           : (max_chunk_len + 1u));
        std::atomic<size_t> next_chunk(0);
        auto* p_next = &next_chunk;
        const size_t n_workers = q4kv_worker_count(n_chunks);
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply(n_workers, q, ^(size_t /*w*/) {
            try {
                std::vector<uint8_t> scratch(scratch_sz);
                std::vector<uint8_t> plane_buf(plane_sz);
                void* scratch_ptr = scratch.empty() ? nullptr : static_cast<void*>(scratch.data());
                for (;;) {
                    if (p_err->load(std::memory_order_relaxed) != 0) break;
                    size_t c = p_next->fetch_add(1, std::memory_order_relaxed);
                    if (c >= n_chunks) break;
                    size_t off = c * cb;
                    size_t len = (off + cb <= rb) ? cb : (rb - off);
                    uint32_t m = ms[c];
                    uint32_t sz = m & ~Q4KV_RAW_FLAG;
                    const uint8_t* cp = src + co[c];
                    if (m & Q4KV_RAW_FLAG) {
                        if (sz != len) { p_err->store(1, std::memory_order_relaxed); break; }
                        if (len > 0) std::memcpy(dst + off, cp, len);
                    } else if (codec_flags == Q4KV_FLAG_FP16_2PLANE_LZFSE) {
                        size_t hlen = len / 2u;
                        if (sz <= hlen) { p_err->store(1, std::memory_order_relaxed); break; }
                        size_t dec = compression_decode_buffer(
                            plane_buf.data(), hlen + 1u, cp + hlen, sz - hlen, scratch_ptr, COMPRESSION_LZFSE);
                        if (dec != hlen) { p_err->store(1, std::memory_order_relaxed); break; }
                        neon_unshuffle_fp16(cp, plane_buf.data(), dst + off, hlen);
                    } else if (codec_flags == Q4KV_FLAG_FP32_4PLANE_LZFSE) {
                        size_t qlen = len / 4u;
                        size_t raw3 = qlen * 3u;
                        if (sz <= raw3) { p_err->store(1, std::memory_order_relaxed); break; }
                        size_t dec = compression_decode_buffer(
                            plane_buf.data(), qlen + 1u, cp + raw3, sz - raw3, scratch_ptr, COMPRESSION_LZFSE);
                        if (dec != qlen) { p_err->store(1, std::memory_order_relaxed); break; }
                        neon_unshuffle_fp32(cp, cp + qlen, cp + 2u * qlen, plane_buf.data(), dst + off, qlen);
                    } else {
                        size_t dec = compression_decode_buffer(
                            plane_buf.data(), len + 1u, cp, sz, scratch_ptr, COMPRESSION_LZ4);
                        if (dec != len) { p_err->store(1, std::memory_order_relaxed); break; }
                        if (len > 0) std::memcpy(dst + off, plane_buf.data(), len);
                    }
                }
            } catch (const std::bad_alloc&) {
                p_err->store(2, std::memory_order_relaxed);
            } catch (...) {
                p_err->store(1, std::memory_order_relaxed);
            }
        });
    }
    Py_END_ALLOW_THREADS
    guard.release();

    int err = err_flag.load();
    if (err != 0) {
        Py_DECREF(out_obj);
        if (err == 2) return PyErr_NoMemory();
        PyErr_SetString(PyExc_ValueError, "Q4KV decompression failed");
        return nullptr;
    }
    return out_obj;
}

// =========================================================================
// Module registration
// =========================================================================

static PyMethodDef module_methods[] = {
    {"pin_pcores", py_pin_pcores, METH_NOARGS,
     "Apply Apple Silicon P-core QoS scheduling hint (QOS_CLASS_USER_INTERACTIVE) to calling thread."},
    {"neon_accept", as_pycfunc(py_neon_accept), METH_FASTCALL,
     "Zero-copy PEP 3118 ARMv8.2-FP16 NEON + Apple GCD speculative verification."},
    {"neon_kv_compress", as_pycfunc(py_neon_kv_compress), METH_FASTCALL | METH_KEYWORDS,
     "Zero-copy PEP 3118 ARM64 NEON (FP16 2-plane / FP32 4-plane) + Apple LZFSE/LZ4 parallel compression."},
    {"neon_kv_decompress", as_pycfunc(py_neon_kv_decompress), METH_FASTCALL,
     "Parallel Apple GCD + LZFSE/LZ4 + ARM64 NEON (FP16 2-plane / FP32 4-plane) decompression."},
    {nullptr, nullptr, 0, nullptr},
};

static PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    "_qwen4_native",
    "Native C++20 + CPython C-API + ARMv8.2-FP16 NEON + Apple GCD acceleration module for Qwen4-35B-A3B-MLX.",
    -1,
    module_methods,
};

}  // namespace

PyMODINIT_FUNC PyInit__qwen4_native(void) {
    if (!G.init()) return nullptr;
    if (PyType_Ready(&SeededRngType) < 0) return nullptr;
    if (PyType_Ready(&FastPromptLookupType) < 0) return nullptr;
    if (PyType_Ready(&KVTailType) < 0) return nullptr;
    if (PyType_Ready(&DecodeRunnerType) < 0) return nullptr;
    if (PyType_Ready(&BatchKVTailType) < 0) return nullptr;
    if (PyType_Ready(&BatchDecodeRunnerType) < 0) return nullptr;

    PyRef mod(PyModule_Create(&module_def));
    if (!mod) return nullptr;

    if (PyModule_AddObjectRef(mod.p, "SeededRng", reinterpret_cast<PyObject*>(&SeededRngType)) < 0) return nullptr;
    if (PyModule_AddObjectRef(mod.p, "FastPromptLookup", reinterpret_cast<PyObject*>(&FastPromptLookupType)) < 0) return nullptr;
    if (PyModule_AddObjectRef(mod.p, "KVTail", reinterpret_cast<PyObject*>(&KVTailType)) < 0) return nullptr;
    if (PyModule_AddObjectRef(mod.p, "DecodeRunner", reinterpret_cast<PyObject*>(&DecodeRunnerType)) < 0) return nullptr;
    if (PyModule_AddObjectRef(mod.p, "BatchKVTail", reinterpret_cast<PyObject*>(&BatchKVTailType)) < 0) return nullptr;
    if (PyModule_AddObjectRef(mod.p, "BatchDecodeRunner", reinterpret_cast<PyObject*>(&BatchDecodeRunnerType)) < 0) return nullptr;
#ifdef QWEN4_SRC_SHA
    if (PyModule_AddStringConstant(mod.p, "SRC_SHA", QWEN4_SRC_SHA) < 0) return nullptr;
#else
    if (PyModule_AddStringConstant(mod.p, "SRC_SHA", "") < 0) return nullptr;
#endif
    return mod.release();
}

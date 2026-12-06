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

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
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
    PyObject* py_one = nullptr;
    PyObject* kwnames_qsa = nullptr;
    PyObject* kwnames_qsa_s = nullptr;
    PyObject* kwnames_qsa_tail_s = nullptr;
    PyObject* kwnames_flash = nullptr;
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
        if (!(py_one = PyLong_FromLong(1))) return false;
        if (!(kwnames_qsa = PyTuple_Pack(2, s_kw_idx_vals_tail, s_kw_base_blocks))) return false;
        if (!(kwnames_qsa_s = PyTuple_Pack(1, s_kw_idx_stride))) return false;
        if (!(kwnames_qsa_tail_s = PyTuple_Pack(3, s_kw_idx_vals_tail, s_kw_base_blocks, s_kw_idx_stride))) return false;
        if (!(kwnames_flash = PyTuple_Pack(3, s_kw_keys_tail, s_kw_values_tail, s_kw_base_len))) return false;

        PyRef slice_all(PySlice_New(Py_None, Py_None, Py_None));
        if (!slice_all) return false;
        for (int pos = 0; pos < 256; ++pos) {
            PyRef a(PyLong_FromLong(pos));
            PyRef b(PyLong_FromLong(pos + 1));
            PyRef sl1(PySlice_New(a.p, b.p, Py_None));
            if (!sl1) return false;
            slice_1[pos] = PyTuple_Pack(3, Py_Ellipsis, sl1.p, slice_all.p);
            if (!slice_1[pos]) return false;

            if (pos >= 3) {
                PyRef a4(PyLong_FromLong(pos - 3));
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

static PyTypeObject SeededRngType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "_qwen4_native.SeededRng",
    .tp_basicsize = sizeof(SeededRngObj),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Lightweight native xoroshiro128+ PRNG seeded from mx.random for reproducible verify.",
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
    Py_buffer view = {};
    if (PyObject_GetBuffer(seq_obj, &view, PyBUF_FULL_RO) == 0) {
        bool ok_buf = (view.ndim == 1 && PyBuffer_IsContiguous(&view, 'C') && view.format);
        if (ok_buf && (std::strcmp(view.format, "i") == 0 || std::strcmp(view.format, "l") == 0 ||
                       std::strcmp(view.format, "q") == 0)) {
            Py_ssize_t total = view.shape[0];
            Py_ssize_t start = (total > MAX_INDEX_TOKENS) ? (total - MAX_INDEX_TOKENS) : 0;
            int32_t n = static_cast<int32_t>(total - start);
            self->n = n;
            if (std::strcmp(view.format, "i") == 0) {
                const int32_t* src = static_cast<const int32_t*>(view.buf) + start;
                std::memcpy(self->h, src, static_cast<size_t>(n) * sizeof(int32_t));
            } else {
                const int64_t* src = static_cast<const int64_t*>(view.buf) + start;
                for (int32_t i = 0; i < n; ++i) self->h[i] = static_cast<int32_t>(src[i]);
            }
            PyBuffer_Release(&view);
            pl_rebuild(self);
            return 0;
        }
        PyBuffer_Release(&view);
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
    long k = PyLong_AsLong(args[0]);
    if (k == -1 && PyErr_Occurred()) return nullptr;
    const int32_t n = self->n;
    if (n < 3 || k <= 0) return PyList_New(0);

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
    int32_t end = (c + k < n) ? static_cast<int32_t>(c + k) : n;
    int32_t len = end - c;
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
    long tok = PyLong_AsLong(args[0]);
    if (tok == -1 && PyErr_Occurred()) return nullptr;
    long k = PyLong_AsLong(args[1]);
    if (k == -1 && PyErr_Occurred()) return nullptr;
    const int32_t n = self->n;
    if (n < 4 || k <= 0) return PyList_New(0);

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
    int32_t end = (c + k < n) ? static_cast<int32_t>(c + k) : n;
    int32_t len = end - c;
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
    float temp = static_cast<float>(PyFloat_AsDouble(args[2]));
    float top_p = static_cast<float>(PyFloat_AsDouble(args[3]));
    float min_p = static_cast<float>(PyFloat_AsDouble(args[4]));
    int32_t min_keep = static_cast<int32_t>(PyLong_AsLong(args[5]));
    int32_t top_k = static_cast<int32_t>(PyLong_AsLong(args[6]));
    PyObject* ua_obj = (nargs > 7) ? args[7] : Py_None;
    PyObject* us_obj = (nargs > 8) ? args[8] : Py_None;
    bool return_pds = (nargs > 9) && PyObject_IsTrue(args[9]);
    PyObject* rng_obj = (nargs > 10) ? args[10] : Py_None;
    if (PyErr_Occurred()) return nullptr;

    Py_buffer view = {};
    if (PyObject_GetBuffer(logits_obj, &view, PyBUF_FULL_RO) != 0) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    if (!view.buf || view.ndim != 2 || !PyBuffer_IsContiguous(&view, 'C') || !view.format || std::strcmp(view.format, "e") != 0) {
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }
    int32_t S = static_cast<int32_t>(view.shape[0]);
    int32_t V = static_cast<int32_t>(view.shape[1]);

    PyRef fast_d(PySequence_Fast(drafts_obj, "drafts must be a sequence"));
    if (!fast_d) { PyBuffer_Release(&view); return nullptr; }
    int32_t n = static_cast<int32_t>(PySequence_Fast_GET_SIZE(fast_d.p));
    if (S != n + 1 || S <= 0 || S > 64) {
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }
    int32_t drafts[64];
    PyObject** d_items = PySequence_Fast_ITEMS(fast_d.p);
    for (int32_t i = 0; i < n; ++i) {
        long dv = PyLong_AsLong(d_items[i]);
        if (dv == -1 && PyErr_Occurred()) { PyBuffer_Release(&view); return nullptr; }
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
        PyBuffer_Release(&view);
        if (!ok) Py_RETURN_NONE;
        return Py_BuildValue("(iiO)", m, final_tok, Py_None);
    }
    if (temp < 0.0f) {
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }

    FastRng* rng_ptr = nullptr;
    if (rng_obj == Py_None) {
        rng_ptr = get_tl_rng();
    } else if (Py_IS_TYPE(rng_obj, &SeededRngType)) {
        rng_ptr = &reinterpret_cast<SeededRngObj*>(rng_obj)->rng;
        if (rng_ptr->s0 == 0 && rng_ptr->s1 == 0) rng_ptr->s0 = 0x243f6a8885a308d3ULL;
    } else {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_TypeError, "rng must be a SeededRng or None");
        return nullptr;
    }

    float u_acc[64], u_samp[64];
    if (ua_obj != Py_None) {
        Py_buffer uav = {};
        if (PyObject_GetBuffer(ua_obj, &uav, PyBUF_FULL_RO) == 0 && uav.ndim == 1 &&
            PyBuffer_IsContiguous(&uav, 'C') && uav.format && std::strcmp(uav.format, "f") == 0 &&
            uav.shape[0] >= n) {
            std::memcpy(u_acc, uav.buf, static_cast<size_t>(n) * sizeof(float));
            PyBuffer_Release(&uav);
        } else {
            if (uav.buf) PyBuffer_Release(&uav);
            PyErr_Clear();
            PyRef fua(PySequence_Fast(ua_obj, "u_accepts must be a sequence"));
            if (!fua) { PyBuffer_Release(&view); return nullptr; }
            if (PySequence_Fast_GET_SIZE(fua.p) < n) {
                PyBuffer_Release(&view);
                PyErr_SetString(PyExc_ValueError, "u_accepts is shorter than drafts");
                return nullptr;
            }
            for (int32_t i = 0; i < n; ++i) {
                double v = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(fua.p, i));
                if (v == -1.0 && PyErr_Occurred()) { PyBuffer_Release(&view); return nullptr; }
                u_acc[i] = static_cast<float>(v);
            }
        }
    } else {
        for (int32_t i = 0; i < n; ++i) u_acc[i] = rng_ptr->next_f32();
    }
    if (us_obj != Py_None) {
        Py_buffer usv = {};
        if (PyObject_GetBuffer(us_obj, &usv, PyBUF_FULL_RO) == 0 && usv.ndim == 1 &&
            PyBuffer_IsContiguous(&usv, 'C') && usv.format && std::strcmp(usv.format, "f") == 0 &&
            usv.shape[0] >= S) {
            std::memcpy(u_samp, usv.buf, static_cast<size_t>(S) * sizeof(float));
            PyBuffer_Release(&usv);
        } else {
            if (usv.buf) PyBuffer_Release(&usv);
            PyErr_Clear();
            PyRef fus(PySequence_Fast(us_obj, "u_samples must be a sequence"));
            if (!fus) { PyBuffer_Release(&view); return nullptr; }
            if (PySequence_Fast_GET_SIZE(fus.p) < S) {
                PyBuffer_Release(&view);
                PyErr_SetString(PyExc_ValueError, "u_samples is shorter than the number of rows");
                return nullptr;
            }
            for (int32_t i = 0; i < S; ++i) {
                double v = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(fus.p, i));
                if (v == -1.0 && PyErr_Occurred()) { PyBuffer_Release(&view); return nullptr; }
                u_samp[i] = static_cast<float>(v);
            }
        }
    } else {
        for (int32_t i = 0; i < S; ++i) u_samp[i] = rng_ptr->next_f32();
    }
    if (PyErr_Occurred()) { PyBuffer_Release(&view); return nullptr; }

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
    PyBuffer_Release(&view);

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
    {"kv_k", T_OBJECT_EX, offsetof(KVTailObj, kv_k), 0, nullptr},
    {"kv_v", T_OBJECT_EX, offsetof(KVTailObj, kv_v), 0, nullptr},
    {"idx_k", T_OBJECT_EX, offsetof(KVTailObj, idx_k), 0, nullptr},
    {"idx_v", T_OBJECT_EX, offsetof(KVTailObj, idx_v), 0, nullptr},
    {"kv_cache", T_OBJECT_EX, offsetof(KVTailObj, kv_cache), 0, nullptr},
    {"idx_cache", T_OBJECT_EX, offsetof(KVTailObj, idx_cache), 0, nullptr},
    {nullptr, 0, 0, 0, nullptr},
};

static PyObject* kvtail_reduce(KVTailObj* self, PyObject* /*args*/) {
    return Py_BuildValue(
        "(O(nnOOOOOOi))",
        reinterpret_cast<PyObject*>(Py_TYPE(self)),
        self->base_len, self->length,
        self->kv_k, self->kv_v, self->idx_k, self->idx_v,
        self->kv_cache, self->idx_cache, self->compact_idx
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
    // Attention compiled steps
    PyObject* pre_attn;
    PyObject* pool_block;
    PyObject* post_attn;
    // PLE fast / fallback
    PyObject* ple_embed_kv;
    PyObject* ple_tail;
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
            Py_VISIT(s.fast2);
            Py_VISIT(s.pre_attn); Py_VISIT(s.pool_block); Py_VISIT(s.post_attn);
            Py_VISIT(s.ple_embed_kv); Py_VISIT(s.ple_tail); Py_VISIT(s.ple_module);
            Py_VISIT(s.cb_dn_inj); Py_VISIT(s.cb_dn_noinj);
            Py_VISIT(s.cb_dn_inj_cap); Py_VISIT(s.cb_dn_noinj_cap);
            Py_VISIT(s.cb_dn_inj_all); Py_VISIT(s.cb_dn_noinj_all);
            Py_VISIT(s.cb_att_step); Py_VISIT(s.py_conv_dim); Py_VISIT(s.py_conv_k);
        }
    }
    Py_VISIT(self->embed_tokens); Py_VISIT(self->tile_fn); Py_VISIT(self->tile_reps);
    Py_VISIT(self->final_fast); Py_VISIT(self->hc_mixer); Py_VISIT(self->zx); Py_VISIT(self->zi);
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
            Py_XDECREF(s.fast2);
            Py_XDECREF(s.pre_attn); Py_XDECREF(s.pool_block); Py_XDECREF(s.post_attn);
            Py_XDECREF(s.ple_embed_kv); Py_XDECREF(s.ple_tail); Py_XDECREF(s.ple_module);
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
    Py_CLEAR(self->final_fast); Py_CLEAR(self->hc_mixer); Py_CLEAR(self->zx); Py_CLEAR(self->zi);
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
    self->embed_tokens = get_dict_req("embed_tokens");
    self->tile_fn = get_dict_req("tile_fn");
    self->tile_reps = Py_BuildValue("(iii)", 1, 1, hc);
    self->final_fast = get_dict_req("final_fast");
    {
        PyObject* hm = PyDict_GetItemString(globals_dict, "hc_mixer");
        if (hm && hm != Py_None) { Py_INCREF(hm); self->hc_mixer = hm; }
    }
    self->zx = get_dict_req("zx");
    self->zi = get_dict_req("zi");
    self->mx_array = get_dict_req("mx_array");
    self->mx_int32 = get_dict_req("mx_int32");
    self->mx_depends = get_dict_req("mx_depends");
    self->qsa_topk = get_dict_req("qsa_topk");
    self->indexed_flash_decode = get_dict_req("indexed_flash_decode");
    {
        PyObject* qp = PyDict_GetItemString(globals_dict, "qsa_topk_paged");
        if (qp && qp != Py_None) { Py_INCREF(qp); self->qsa_topk_paged = qp; }
        PyObject* fp = PyDict_GetItemString(globals_dict, "indexed_flash_decode_paged");
        if (fp && fp != Py_None) { Py_INCREF(fp); self->indexed_flash_decode_paged = fp; }
    }
    self->flush_all_tails = get_dict_req("flush_all_tails");
    self->ensure_tail = get_dict_req("ensure_tail");
    self->l_inject = get_dict_req("l_inject");
    if (PyErr_Occurred()) { runner_clear(self); return -1; }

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
        s.is_linear = PyObject_IsTrue(PyDict_GetItemString(d, "is_linear")) == 1;
        s.has_ple = PyObject_IsTrue(PyDict_GetItemString(d, "has_ple")) == 1;
        s.sparse_attention = PyObject_IsTrue(PyDict_GetItemString(d, "sparse_attention")) == 1;
        s.R = static_cast<int>(PyLong_AsLong(PyDict_GetItemString(d, "R")));
        s.block_topk = static_cast<int>(PyLong_AsLong(PyDict_GetItemString(d, "block_topk")));
        s.token_budget = static_cast<int>(PyLong_AsLong(PyDict_GetItemString(d, "token_budget")));
        s.py_R = PyLong_FromLong(s.R);
        s.py_block_topk = PyLong_FromLong(s.block_topk);

        auto opt_ref = [&](const char* k) -> PyObject* {
            PyObject* v = PyDict_GetItemString(d, k);
            if (!v || v == Py_None) return nullptr;
            Py_INCREF(v);
            return v;
        };
        s.fast2 = opt_ref("fast2");
        s.pre_attn = opt_ref("pre_attn");
        s.pool_block = opt_ref("pool_block");
        s.post_attn = opt_ref("post_attn");
        s.ple_embed_kv = opt_ref("ple_embed_kv");
        s.ple_tail = opt_ref("ple_tail");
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
    bool res = (PyObject_IsTrue(v) == 1);
    Py_DECREF(v);
    return res;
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

static PyObject* runner_decode_ready(DecodeRunnerObj* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) { PyErr_SetString(PyExc_TypeError, "decode_ready(cache) takes 1 arg"); return nullptr; }
    if (check_decode_ready(self, args[0])) Py_RETURN_TRUE;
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
            PyObject* pt_args[5] = {h.p, px.p, pinj.p, ple_kv[li].p, c2};
            PyRef pt_out(PyObject_Vectorcall(sl.ple_tail, pt_args, 5, nullptr));
            if (!pt_out || !tuple_n(pt_out.p, 2, "ple_tail")) return false;
            h = PyRef::borrow(PyTuple_GET_ITEM(pt_out.p, 0));
            list_replace_item(clist.p, 2, PyTuple_GET_ITEM(pt_out.p, 1));
            list_replace_item(clist.p, 3, ple_nc3[li].p);
            px = PyRef::borrow(self->zx);
            pinj = PyRef::borrow(self->zi);
        } else {
            PyObject* ij_args[3] = {h.p, px.p, pinj.p};
            h.reset(PyObject_Vectorcall(self->l_inject, ij_args, 3, nullptr));
            if (!h) return false;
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
        PyObject* f_args[5] = {
            h.p, px.p, pinj.p,
            PyList_GET_ITEM(clist.p, 0),
            PyList_GET_ITEM(clist.p, 1),
        };
        PyRef out(PyObject_Vectorcall(sl.fast2, f_args, 5, nullptr));
        if (!out || !tuple_n(out.p, 5, "fast2")) return false;
        h = PyRef::borrow(PyTuple_GET_ITEM(out.p, 0));
        px = PyRef::borrow(PyTuple_GET_ITEM(out.p, 1));
        pinj = PyRef::borrow(PyTuple_GET_ITEM(out.p, 2));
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

    PyObject* pa_args[4] = {h.p, px.p, pinj.p, off_arr};
    PyRef pa_out(PyObject_Vectorcall(sl.pre_attn, pa_args, 4, nullptr));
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
        PyRef kv_uf(PyObject_GetAttr(kv_cache, G.s_update_and_fetch));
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
        PyRef pt(PyObject_GetAttr(c, G.s_page_table));
        PyRef base_len_py(PyObject_GetAttr(c, G.s_base_len));
        PyRef base_blks_py(PyObject_GetAttr(c, G.s_base_blocks));
        PyRef kv_len_py(PyObject_GetAttr(c, G.s_offset));
        if (!arena || !pt || !base_len_py || !base_blks_py || !kv_len_py) return false;
        PyRef ak(PyObject_GetAttr(arena.p, G.s_arena_k));
        PyRef av(PyObject_GetAttr(arena.p, G.s_arena_v));
        PyRef aidx(PyObject_GetAttr(arena.p, G.s_arena_idx));
        PyRef t_k(PyObject_GetAttr(kv_cache, G.s_keys));
        PyRef t_v(PyObject_GetAttr(kv_cache, G.s_values));
        PyRef t_iv(PyObject_GetAttr(idx_cache, G.s_values));
        if (!ak || !av || !aidx || !t_k || !t_v || !t_iv) return false;

        Py_ssize_t kv_len = PyLong_AsSsize_t(kv_len_py.p);
        if (kv_len == -1 && PyErr_Occurred()) return false;
        if (!sl.sparse_attention || kv_len <= sl.token_budget) {
            PyErr_SetString(PyExc_RuntimeError, "LivePagedCacheList requires sparse_attention and kv_len > token_budget");
            return false;
        }
        PyRef nb_py(PyLong_FromSsize_t(kv_len / sl.R));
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
        Py_ssize_t pos = tail->length;
        if (pos < 0 || pos >= self->tail_cap || (need_blk && pos < 3)) {
            PyErr_SetString(PyExc_RuntimeError, "KVTail length out of range");
            return false;
        }
        PyObject* sl1 = G.slice_1[pos];
        if (PyObject_SetItem(tail->kv_k, sl1, k) < 0) return false;
        if (PyObject_SetItem(tail->kv_v, sl1, v) < 0) return false;
        if (PyObject_SetItem(tail->idx_k, sl1, raw_k) < 0) return false;
        tail->length = pos + 1;
        Py_ssize_t kv_len = tail->base_len + tail->length;
        PyRef kv_len_py(PyLong_FromSsize_t(kv_len));
        if (PyObject_SetAttr(kv_cache, G.s_offset, kv_len_py.p) < 0) return false;
        if (PyObject_SetAttr(idx_cache, G.s_offset, kv_len_py.p) < 0) return false;

        if (need_blk) {
            PyRef w4(PyObject_GetItem(tail->idx_k, G.slice_4[pos]));
            if (!w4) return false;
            PyObject* pb_args[2] = {w4.p, off_blk};
            PyRef pb(PyObject_Vectorcall(sl.pool_block, pb_args, 2, nullptr));
            if (!pb) return false;
            PyObject* iv_sl = tail->compact_idx ? G.slice_1[pos / sl.R] : sl1;
            if (PyObject_SetItem(tail->idx_v, iv_sl, pb.p) < 0) return false;
        }

        PyRef idx_vals(PyObject_GetAttr(idx_cache, G.s_values));
        PyRef kv_keys(PyObject_GetAttr(kv_cache, G.s_keys));
        PyRef kv_vals(PyObject_GetAttr(kv_cache, G.s_values));
        if (!idx_vals || !kv_keys || !kv_vals) return false;

        PyRef nb_py(PyLong_FromSsize_t(kv_len / sl.R));
        if (tail->cached_bl != tail->base_len || !tail->py_base_len || !tail->py_base_blocks) {
            Py_XSETREF(tail->py_base_len, PyLong_FromSsize_t(tail->base_len));
            Py_XSETREF(tail->py_base_blocks, PyLong_FromSsize_t(tail->base_len / sl.R));
            if (!tail->py_base_len || !tail->py_base_blocks) return false;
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
        PyRef kv_uf(PyObject_GetAttr(kv_cache, G.s_update_and_fetch));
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
        PyRef idx_vals(PyObject_GetAttr(idx_cache, G.s_values));
        PyRef kv_keys(PyObject_GetAttr(kv_cache, G.s_keys));
        PyRef kv_vals(PyObject_GetAttr(kv_cache, G.s_values));
        if (!idx_keys || !idx_vals || !kv_keys || !kv_vals) return false;

        if (!is_compact && need_blk) {
            PyRef a4(PyLong_FromSsize_t(n_new - 4));
            PyRef b4(PyLong_FromSsize_t(n_new));
            PyRef a1(PyLong_FromSsize_t(n_new - 1));
            PyRef sall(PySlice_New(Py_None, Py_None, Py_None));
            PyRef sl4(PySlice_New(a4.p, b4.p, Py_None));
            PyRef sl1(PySlice_New(a1.p, b4.p, Py_None));
            PyRef tup4(PyTuple_Pack(3, Py_Ellipsis, sl4.p, sall.p));
            PyRef tup1(PyTuple_Pack(3, Py_Ellipsis, sl1.p, sall.p));
            PyRef w4(PyObject_GetItem(idx_keys.p, tup4.p));
            if (!w4) return false;
            PyObject* pb_args[2] = {w4.p, off_blk};
            PyRef pb(PyObject_Vectorcall(sl.pool_block, pb_args, 2, nullptr));
            if (!pb) return false;
            if (PyObject_SetItem(idx_vals.p, tup1.p, pb.p) < 0) return false;
        }

        Py_ssize_t kv_len = n_new;
        PyRef kv_len_py(PyLong_FromSsize_t(kv_len));
        if (kv_len > sl.token_budget && sl.sparse_attention) {
            PyRef nb_py(PyLong_FromSsize_t(kv_len / sl.R));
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
    px = PyRef::borrow(PyTuple_GET_ITEM(po_out.p, 1));
    pinj = PyRef::borrow(PyTuple_GET_ITEM(po_out.p, 2));
    return true;
}

static inline bool flush_delayed_hc(DecodeRunnerObj* self, PyRef& h, PyRef& px, PyRef& pinj, bool reset_to_zeros) {
    if (px) {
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
        PyObject* fn = nullptr;
        if (cap_dict) {
            if (use_all) fn = px ? sl.cb_dn_inj_all : sl.cb_dn_noinj_all;
            else fn = px ? sl.cb_dn_inj_cap : sl.cb_dn_noinj_cap;
        } else {
            fn = px ? sl.cb_dn_inj : sl.cb_dn_noinj;
        }
        if (!fn) {
            PyErr_Format(PyExc_RuntimeError, "slot %d lacks cb_dn callable for verify_forward", li);
            return false;
        }
        PyRef out;
        if (px) {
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
        px = PyRef::borrow(PyTuple_GET_ITEM(out.p, 1));
        pinj = PyRef::borrow(PyTuple_GET_ITEM(out.p, 2));
        list_replace_item(clist.p, 0, PyTuple_GET_ITEM(out.p, 3));
        list_replace_item(clist.p, 1, PyTuple_GET_ITEM(out.p, 4));
        if (cap_dict) {
            PyRef key(PyLong_FromVoidPtr(c));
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
            if (!key || !rec || PyDict_SetItem(cap_dict, key.p, rec.p) < 0) return false;
        }
        return true;
    }

    if (!sl.cb_att_step) {
        PyErr_Format(PyExc_RuntimeError, "slot %d lacks cb_att_step callable for verify_forward", li);
        return false;
    }
    PyObject* px_arg = px ? px.p : Py_None;
    PyObject* pinj_arg = pinj ? pinj.p : Py_None;
    PyObject* a_args[6] = {h.p, px_arg, pinj_arg, off_arr, c, S_py};
    PyRef a_out(PyObject_Vectorcall(sl.cb_att_step, a_args, 6, nullptr));
    if (!a_out || !tuple_n(a_out.p, 3, "cb_att_step")) return false;
    h = PyRef::borrow(PyTuple_GET_ITEM(a_out.p, 0));
    px = PyRef::borrow(PyTuple_GET_ITEM(a_out.p, 1));
    pinj = PyRef::borrow(PyTuple_GET_ITEM(a_out.p, 2));
    return true;
}

// Native C++ 40-layer S=1 forward pass:
//   runner.forward(ids, cache, capture_is_none[, use_kv_tail[, capture_hidden]])
static PyObject* runner_forward(DecodeRunnerObj* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 3 || nargs > 5) {
        PyErr_SetString(PyExc_TypeError, "forward(ids, cache, capture_is_none[, use_kv_tail[, capture_hidden]]) takes 3 to 5 args");
        return nullptr;
    }
    PyObject* ids = args[0];
    PyObject* cache = args[1];
    bool capture_none = (PyObject_IsTrue(args[2]) == 1);
    bool tail_enabled = (nargs >= 4) ? (PyObject_IsTrue(args[3]) == 1) : self->use_kv_tail;
    bool capture_hidden = (nargs >= 5) ? (PyObject_IsTrue(args[4]) == 1) : false;

    if (!self->slots || self->n_layers <= 0) {
        PyErr_SetString(PyExc_RuntimeError, "DecodeRunner is not initialised");
        return nullptr;
    }
    if (!PyList_Check(cache) || PyList_GET_SIZE(cache) != self->n_layers) {
        PyErr_SetString(PyExc_ValueError, "cache must be a list of length n_layers");
        return nullptr;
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
                PyRef tl(PyObject_GetAttrString(fa_tail.p, "length"));
                if (!tl) return nullptr;
                tlen = PyLong_AsSsize_t(tl.p);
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
        for (int pi = 0; pi < self->n_ple; ++pi) {
            int li = self->ple_layers[pi];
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
    PyRef off_arr;
    {
        PyObject* a_args[2] = {off_py.p, self->mx_int32};
        off_arr.reset(PyObject_Vectorcall(self->mx_array, a_args, 2, nullptr));
        if (!off_arr) return nullptr;
    }
    Py_ssize_t n_new = off + 1;
    bool need_blk = (n_new % 4 == 0);
    PyRef off_blk;
    if (need_blk) {
        PyRef ob_py(PyLong_FromSsize_t(n_new - 4));
        PyObject* a_args[2] = {ob_py.p, self->mx_int32};
        off_blk.reset(PyObject_Vectorcall(self->mx_array, a_args, 2, nullptr));
        if (!off_blk) return nullptr;
    }

    // 5. 40-layer S=1 decode loop
    for (int li = 0; li < self->n_layers; ++li) {
        if (!run_s1_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj,
                          ple_kv, ple_nc3, off, n_new, need_blk, off_arr.p,
                          need_blk ? off_blk.p : Py_None, tail_enabled, true)) {
            return nullptr;
        }
    }

    if (capture_hidden && self->hc_mixer) {
        PyObject* ij_args[3] = {h.p, px.p, pinj.p};
        PyRef hm(PyObject_Vectorcall(self->l_inject, ij_args, 3, nullptr));
        if (!hm) return nullptr;
        PyObject* mx_args[1] = {hm.p};
        PyRef out(PyObject_Vectorcall(self->hc_mixer, mx_args, 1, nullptr));
        if (!out) return nullptr;
        return PyTuple_Pack(2, out.p, hm.p);
    }
    PyObject* fin_args[3] = {h.p, px.p, pinj.p};
    return PyObject_Vectorcall(self->final_fast, fin_args, 3, nullptr);
}

// Native C++ 40-layer canonical-S (2 <= S <= 64) verify forward pass:
//   runner.verify_forward(ids, cache, S, cap_dict_or_none, capture_hidden)
static PyObject* runner_verify_forward(DecodeRunnerObj* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 5) {
        PyErr_SetString(PyExc_TypeError, "verify_forward(ids, cache, S, cap_dict_or_none, capture_hidden) takes 5 args");
        return nullptr;
    }
    PyObject* ids = args[0];
    PyObject* cache = args[1];
    Py_ssize_t S = PyLong_AsSsize_t(args[2]);
    if (S == -1 && PyErr_Occurred()) return nullptr;
    PyObject* cap_dict = (args[3] == Py_None) ? nullptr : args[3];
    bool capture_hidden = (PyObject_IsTrue(args[4]) == 1);

    if (!self->slots || self->n_layers <= 0 || !self->hc_mixer) {
        PyErr_SetString(PyExc_RuntimeError, "DecodeRunner verify_forward requires hc_mixer and initialized slots");
        return nullptr;
    }
    if (cap_dict && !PyDict_Check(cap_dict)) {
        PyErr_SetString(PyExc_TypeError, "cap_dict must be a dict or None");
        return nullptr;
    }
    if (!PyList_Check(cache) || PyList_GET_SIZE(cache) != self->n_layers) {
        PyErr_SetString(PyExc_ValueError, "cache must be a list of length n_layers");
        return nullptr;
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
    PyRef off_arr;
    {
        PyObject* a_args[2] = {off_py.p, self->mx_int32};
        off_arr.reset(PyObject_Vectorcall(self->mx_array, a_args, 2, nullptr));
        if (!off_arr) return nullptr;
    }
    PyRef S_py(PyLong_FromSsize_t(S));

    PyRef px, pinj;
    bool use_all = (cap_dict != nullptr && S <= 3);

    for (int li = 0; li < self->n_layers; ++li) {
        if (!run_verify_layer(self, li, PyList_GET_ITEM(cache, li), ids, h, px, pinj,
                              off_arr.p, S_py.p, cap_dict, use_all, true)) {
            return nullptr;
        }
    }

    if (px) {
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
    {"forward", as_pycfunc(runner_forward), METH_FASTCALL, "Native C++ 40-layer S=1 decode forward."},
    {"verify_forward", as_pycfunc(runner_verify_forward), METH_FASTCALL, "Native C++ 40-layer S=2..64 verify forward."},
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
// 6. ARM64 NEON vuzpq_u8 Byte-Plane Bitshuffle + Apple Compression (LZFSE/LZ4)
//    Zero-copy PEP 3118 KV-cache compression/decompression across GCD P-cores:
//    - float16 buffers: NEON vuzpq_u8 splits [lo mantissa | hi exp+sign]; raw lo +
//      Apple LZFSE hi-plane (~1.17-1.4x lossless, ~5.4 GB/s enc, ~23 GB/s dec).
//    - non-fp16 buffers (e.g. fp32 DeltaNet states): chunked Apple LZ4.
// =========================================================================

static inline void neon_shuffle_fp16(const uint8_t* src, uint8_t* dst_lo, uint8_t* dst_hi, size_t n_half) {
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

static inline void neon_unshuffle_fp16(const uint8_t* src_lo, const uint8_t* src_hi, uint8_t* dst, size_t n_half) {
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

struct Q4KVHeader {
    uint32_t magic;       // 'Q4KV' = 0x564B3451
    uint32_t flags;       // bit 0 = fp16 split-plane LZFSE, else LZ4
    uint64_t raw_bytes;
    uint32_t chunk_bytes;
    uint32_t n_chunks;
};
static constexpr uint32_t Q4KV_MAGIC = 0x564B3451u;
static constexpr uint32_t Q4KV_RAW_FLAG = 0x80000000u;

static PyObject* py_neon_kv_compress(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 2) {
        PyErr_SetString(PyExc_TypeError, "neon_kv_compress(buf, is_fp16=True)");
        return nullptr;
    }
    int is_fp16 = (nargs >= 2) ? PyObject_IsTrue(args[1]) : 1;
    if (is_fp16 < 0) return nullptr;

    Py_buffer view = {};
    if (PyObject_GetBuffer(args[0], &view, PyBUF_STRIDES | PyBUF_ND) < 0) return nullptr;
    if (!PyBuffer_IsContiguous(&view, 'C')) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "neon_kv_compress requires a C-contiguous buffer");
        return nullptr;
    }
    const uint8_t* src = static_cast<const uint8_t*>(view.buf);
    const size_t raw_bytes = static_cast<size_t>(view.len);
    const bool use_fp16 = (is_fp16 != 0) && (raw_bytes >= 65536) && ((raw_bytes & 1u) == 0);
    const size_t chunk_bytes = 4u * 1024u * 1024u;
    const size_t n_chunks = raw_bytes ? ((raw_bytes + chunk_bytes - 1) / chunk_bytes) : 0;

    std::vector<std::vector<uint8_t>> payloads(n_chunks);
    std::vector<uint32_t> meta_sz(n_chunks, 0u);

    Py_BEGIN_ALLOW_THREADS
    if (n_chunks > 0) {
        auto* pl = payloads.data();
        auto* ms = meta_sz.data();
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply(n_chunks, q, ^(size_t c) {
            size_t off = c * chunk_bytes;
            size_t len = (off + chunk_bytes <= raw_bytes) ? chunk_bytes : (raw_bytes - off);
            if (use_fp16) {
                size_t hlen = len / 2;
                std::vector<uint8_t> lo(hlen), hi(hlen), hi_c(hlen + 65536);
                neon_shuffle_fp16(src + off, lo.data(), hi.data(), hlen);
                size_t csz = compression_encode_buffer(hi_c.data(), hi_c.size(), hi.data(), hlen, nullptr, COMPRESSION_LZFSE);
                if (csz > 0 && csz < hlen) {
                    pl[c].resize(hlen + csz);
                    std::memcpy(pl[c].data(), lo.data(), hlen);
                    std::memcpy(pl[c].data() + hlen, hi_c.data(), csz);
                    ms[c] = static_cast<uint32_t>(hlen + csz);
                } else {
                    pl[c].assign(src + off, src + off + len);
                    ms[c] = Q4KV_RAW_FLAG | static_cast<uint32_t>(len);
                }
            } else {
                std::vector<uint8_t> buf(len + 65536);
                size_t csz = compression_encode_buffer(buf.data(), buf.size(), src + off, len, nullptr, COMPRESSION_LZ4);
                if (csz > 0 && csz < len) {
                    pl[c].assign(buf.data(), buf.data() + csz);
                    ms[c] = static_cast<uint32_t>(csz);
                } else {
                    pl[c].assign(src + off, src + off + len);
                    ms[c] = Q4KV_RAW_FLAG | static_cast<uint32_t>(len);
                }
            }
        });
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&view);

    size_t total_payload = 0;
    for (size_t c = 0; c < n_chunks; ++c) total_payload += payloads[c].size();
    const size_t hdr_bytes = sizeof(Q4KVHeader) + n_chunks * sizeof(uint32_t);
    PyObject* out_obj = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(hdr_bytes + total_payload));
    if (!out_obj) return nullptr;
    uint8_t* dst = reinterpret_cast<uint8_t*>(PyBytes_AS_STRING(out_obj));
    Q4KVHeader hdr{
        Q4KV_MAGIC,
        use_fp16 ? 1u : 0u,
        static_cast<uint64_t>(raw_bytes),
        static_cast<uint32_t>(chunk_bytes),
        static_cast<uint32_t>(n_chunks),
    };
    std::memcpy(dst, &hdr, sizeof(hdr));
    if (n_chunks > 0) {
        std::memcpy(dst + sizeof(hdr), meta_sz.data(), n_chunks * sizeof(uint32_t));
    }
    size_t woff = hdr_bytes;
    for (size_t c = 0; c < n_chunks; ++c) {
        if (!payloads[c].empty()) {
            std::memcpy(dst + woff, payloads[c].data(), payloads[c].size());
            woff += payloads[c].size();
        }
    }
    return out_obj;
}

static PyObject* py_neon_kv_decompress(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) {
        PyErr_SetString(PyExc_TypeError, "neon_kv_decompress(buf)");
        return nullptr;
    }
    Py_buffer view = {};
    if (PyObject_GetBuffer(args[0], &view, PyBUF_STRIDES | PyBUF_ND) < 0) return nullptr;
    if (!PyBuffer_IsContiguous(&view, 'C') || static_cast<size_t>(view.len) < sizeof(Q4KVHeader)) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "invalid Q4KV compressed buffer");
        return nullptr;
    }
    const uint8_t* src = static_cast<const uint8_t*>(view.buf);
    const size_t src_len = static_cast<size_t>(view.len);
    Q4KVHeader hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != Q4KV_MAGIC || (hdr.flags & ~1u) != 0 || hdr.chunk_bytes == 0 || hdr.chunk_bytes > (64u << 20)) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "bad Q4KV header magic, flags, or chunk size");
        return nullptr;
    }
    const bool use_fp16 = (hdr.flags & 1u) != 0;
    if (use_fp16 && ((hdr.raw_bytes & 1u) != 0 || (hdr.chunk_bytes & 1u) != 0)) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "Q4KV fp16 stream requires even raw_bytes and chunk_bytes");
        return nullptr;
    }
    const size_t n_chunks = hdr.n_chunks;
    const size_t expect_chunks = hdr.raw_bytes ? ((hdr.raw_bytes + hdr.chunk_bytes - 1) / hdr.chunk_bytes) : 0;
    const size_t hdr_bytes = sizeof(Q4KVHeader) + n_chunks * sizeof(uint32_t);
    if (n_chunks != expect_chunks || hdr_bytes > src_len || hdr.raw_bytes > static_cast<uint64_t>(PY_SSIZE_T_MAX)) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "corrupt Q4KV chunk table");
        return nullptr;
    }
    std::vector<uint32_t> meta_sz(n_chunks);
    std::vector<size_t> c_offs(n_chunks);
    if (n_chunks > 0) std::memcpy(meta_sz.data(), src + sizeof(hdr), n_chunks * sizeof(uint32_t));
    size_t pos = hdr_bytes;
    for (size_t c = 0; c < n_chunks; ++c) {
        uint32_t sz = meta_sz[c] & ~Q4KV_RAW_FLAG;
        c_offs[c] = pos;
        if (sz > src_len - pos) {
            PyBuffer_Release(&view);
            PyErr_SetString(PyExc_ValueError, "truncated Q4KV chunk payload");
            return nullptr;
        }
        pos += sz;
    }

    PyObject* out_obj = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(hdr.raw_bytes));
    if (!out_obj) { PyBuffer_Release(&view); return nullptr; }
    uint8_t* dst = reinterpret_cast<uint8_t*>(PyBytes_AS_STRING(out_obj));
    std::atomic<int> err_flag(0);

    Py_BEGIN_ALLOW_THREADS
    if (n_chunks > 0) {
        const auto* ms = meta_sz.data();
        const auto* co = c_offs.data();
        auto* p_err = &err_flag;
        const size_t cb = hdr.chunk_bytes;
        const size_t rb = static_cast<size_t>(hdr.raw_bytes);
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply(n_chunks, q, ^(size_t c) {
            size_t off = c * cb;
            size_t len = (off + cb <= rb) ? cb : (rb - off);
            uint32_t m = ms[c];
            uint32_t sz = m & ~Q4KV_RAW_FLAG;
            const uint8_t* cp = src + co[c];
            if (m & Q4KV_RAW_FLAG) {
                if (sz != len) { p_err->store(1, std::memory_order_relaxed); return; }
                std::memcpy(dst + off, cp, len);
            } else if (use_fp16) {
                size_t hlen = len / 2;
                if (sz <= hlen) { p_err->store(1, std::memory_order_relaxed); return; }
                std::vector<uint8_t> hi(hlen);
                size_t dec = compression_decode_buffer(hi.data(), hlen, cp + hlen, sz - hlen, nullptr, COMPRESSION_LZFSE);
                if (dec != hlen) { p_err->store(1, std::memory_order_relaxed); return; }
                neon_unshuffle_fp16(cp, hi.data(), dst + off, hlen);
            } else {
                size_t dec = compression_decode_buffer(dst + off, len, cp, sz, nullptr, COMPRESSION_LZ4);
                if (dec != len) { p_err->store(1, std::memory_order_relaxed); return; }
            }
        });
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&view);

    if (err_flag.load() != 0) {
        Py_DECREF(out_obj);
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
    {"neon_kv_compress", as_pycfunc(py_neon_kv_compress), METH_FASTCALL,
     "Zero-copy PEP 3118 ARM64 NEON vuzpq_u8 + Apple LZFSE/LZ4 parallel KV compression."},
    {"neon_kv_decompress", as_pycfunc(py_neon_kv_decompress), METH_FASTCALL,
     "Parallel Apple GCD + LZFSE/LZ4 + ARM64 NEON vzipq_u8 KV decompression."},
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

    PyObject* m = PyModule_Create(&module_def);
    if (!m) return nullptr;

    Py_INCREF(&SeededRngType);
    PyModule_AddObject(m, "SeededRng", reinterpret_cast<PyObject*>(&SeededRngType));
    Py_INCREF(&FastPromptLookupType);
    PyModule_AddObject(m, "FastPromptLookup", reinterpret_cast<PyObject*>(&FastPromptLookupType));
    Py_INCREF(&KVTailType);
    PyModule_AddObject(m, "KVTail", reinterpret_cast<PyObject*>(&KVTailType));
    Py_INCREF(&DecodeRunnerType);
    PyModule_AddObject(m, "DecodeRunner", reinterpret_cast<PyObject*>(&DecodeRunnerType));
#ifdef QWEN4_SRC_SHA
    PyModule_AddStringConstant(m, "SRC_SHA", QWEN4_SRC_SHA);
#else
    PyModule_AddStringConstant(m, "SRC_SHA", "");
#endif
    return m;
}

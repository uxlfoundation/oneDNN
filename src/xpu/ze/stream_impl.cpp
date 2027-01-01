/*******************************************************************************
* Copyright 2026 Intel Corporation
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#include "xpu/ze/stream_impl.hpp"
#include "xpu/ze/memory_storage.hpp"

namespace dnnl {
namespace impl {
namespace xpu {
namespace ze {

status_t stream_impl_t::init(ze_context_handle_t context,
        ze_device_handle_t device, engine_kind_t kind) {
    if (!list_) {
        assert(context && device);

        ze_command_queue_desc_t command_queue_desc {};
        command_queue_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        command_queue_desc.ordinal = 0;
        command_queue_desc.index = 0;
        command_queue_desc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        command_queue_desc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
        command_queue_desc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;

        ZE_CHECK(ze::zeCommandListCreateImmediate(
                context, device, &command_queue_desc, &list_.unwrap()));
    } else {
        ZE_CHECK(ze::zeCommandListGetContextHandle(list_, &context));
    }

    // Initializes the verbose profiler for supported runtimes for non-blocked
    // logging. The profiler initialization must precede stream initialization
    // to ensure the event pool is created with the correct
    // ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP flag to query profiling info during
    // logging operation.
    // Note: The verbose profiler is enabled only if exec profiling is on when
    // the stream is created. dnnl_set_verbose() can disable it at runtime, but
    // enabling exec profiling after stream creation falls back to
    // host-measured timings.
    init_verbose_profiler(kind);

    if ((flags() & stream_flags::out_of_order) && is_profiling_enabled()) {
        VERROR(common, ze,
                "Level Zero kernel profiling is not supported with "
                "out-of-order queues");
        return status::invalid_arguments;
    } else if ((flags() & stream_flags::out_of_order) || is_profiling_enabled()
            || is_verbose_profiler_enabled()) {
        CHECK(add_event_pool());
    }

    return status::success;
}

status_t stream_impl_t::add_event_pool() {
    ze_context_handle_t context;
    ZE_CHECK(ze::zeCommandListGetContextHandle(list_, &context));

    ze_event_pool_flags_t flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    if (is_profiling_enabled() || is_verbose_profiler_enabled())
        flags |= ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;

    ze_event_pool_desc_t event_pool_desc {};
    event_pool_desc.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    event_pool_desc.flags = flags;
    event_pool_desc.count = event_pool_count_;

    event_pools_.emplace_back();
    ZE_CHECK(ze::zeEventPoolCreate(context, &event_pool_desc, 0, nullptr,
            &event_pools_.back().unwrap()));
    return status::success;
}

const xpu::ze::context_t &stream_impl_t::ze_ctx() const {
    return ctx_.get();
}

xpu::ze::context_t &stream_impl_t::ze_ctx() {
    static xpu::ze::context_t empty_ctx {};
    return ctx_.get_or_set(empty_ctx);
}

xpu::context_t &stream_impl_t::ctx() {
    return ze_ctx();
}

const xpu::context_t &stream_impl_t::ctx() const {
    return ze_ctx();
}

ze_event_handle_t stream_impl_t::get_output_event() const {
    const auto &ze_deps = event_t::from(ctx().get_deps());
    if (ze_deps.size() > 0) return ze_deps[ze_deps.size() - 1];

    return nullptr;
}

ze_event_handle_t stream_impl_t::create_event() {
    if (event_pools_.empty()) return nullptr;

    uint32_t index = static_cast<uint32_t>(events_.size() % event_pool_count_);
    size_t needed_pools = events_.size() / event_pool_count_ + 1;
    if (event_pools_.size() < needed_pools) {
        if (add_event_pool() != status::success) return nullptr;
    }

    ze_event_desc_t event_desc = {};
    event_desc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
    event_desc.pNext = nullptr;
    event_desc.index = index;
    event_desc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
    event_desc.wait = ZE_EVENT_SCOPE_FLAG_HOST;

    ze_event_handle_t event;
    auto ze_status
            = ze::zeEventCreate(event_pools_.back(), &event_desc, &event);
    if (ze_status != ZE_RESULT_SUCCESS) return nullptr;

    events_.emplace_back(event);
    ++event_epoch_;

    return event;
}

void stream_impl_t::reset_events() {
    events_.clear();
    if (!event_pools_.empty()) event_pools_.resize(1);
    ++event_epoch_;
}

status_t stream_impl_t::wait() {
    bool can_reclaim = false;
    uint64_t synced_epoch = 0;
    if (can_reclaim_events()
            && !has_external_events_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> guard(list_mutex());
        if (in_flight_ops_ == 0 && !events_.empty()
                && !has_external_events_.load(std::memory_order_acquire)) {
            can_reclaim = true;
            synced_epoch = event_epoch_;
        }
    }

    ZE_CHECK(ze::zeCommandListHostSynchronize(list_, UINT64_MAX));

    if (can_reclaim
            && !has_external_events_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> guard(list_mutex());
        // Reclaim non-profiling events only when no operation is in flight,
        // no external event handles were exposed, and the monotonic epoch is
        // unchanged since before host synchronization (prevents ABA).
        if (can_reclaim_events()
                && !has_external_events_.load(std::memory_order_acquire)
                && in_flight_ops_ == 0 && event_epoch_ == synced_epoch) {
            reset_events();
        }
    }

    return status::success;
}

status_t stream_impl_t::barrier() {
    ZE_CHECK(ze::zeCommandListAppendBarrier(list_, nullptr, 0, nullptr));

    return status::success;
}

status_t stream_impl_t::init_verbose_profiler(engine_kind_t eng) {
    use_verbose_profiler_ = false;
    if (!get_verbose(verbose_t::exec_profile)) return status::success;
    if (eng != engine_kind::gpu) return status::success;
    // verbose profiling support is only for in-order queues
    if (flags() & stream_flags::out_of_order) return status::success;
    use_verbose_profiler_ = true;
    return status::success;
}

status_t stream_impl_t::init_flags(
        unsigned *flags, ze_command_list_handle_t list, bool profiling) {
    *flags = 0;

    // Resolve command list ordering dynamically so builds stay compatible with
    // Level Zero headers older than v1.32.0 (spec v1.17.24), which introduced
    // zeCommandListGetFlags and zeCommandListImmediateGetFlags.
    using ze_is_immediate_fn_t = ze_result_t(ZE_APICALL *)(
            ze_command_list_handle_t, ze_bool_t *);
    using ze_list_get_flags_fn_t = ze_result_t(ZE_APICALL *)(
            ze_command_list_handle_t, ze_command_list_flags_t *);
    using ze_imm_get_flags_fn_t = ze_result_t(ZE_APICALL *)(
            ze_command_list_handle_t, ze_command_queue_flags_t *);

    static auto pfn_is_immediate = find_ze_symbol<ze_is_immediate_fn_t>(
            "zeCommandListIsImmediate", /* warn_if_missing = */ false);
    static auto pfn_list_get_flags = find_ze_symbol<ze_list_get_flags_fn_t>(
            "zeCommandListGetFlags", /* warn_if_missing = */ false);
    static auto pfn_imm_get_flags = find_ze_symbol<ze_imm_get_flags_fn_t>(
            "zeCommandListImmediateGetFlags", /* warn_if_missing = */ false);

    // Level Zero command lists (regular and immediate) are out-of-order by
    // default. Only mark the stream in-order when the runtime confirms
    // IN_ORDER; otherwise fall back to out-of-order to preserve
    // intra-primitive ordering and avoid silent data races.
    bool is_in_order = false;
    ze_bool_t is_immediate = false;
    if (pfn_is_immediate
            && pfn_is_immediate(list, &is_immediate) == ZE_RESULT_SUCCESS) {
        if (is_immediate && pfn_imm_get_flags) {
            ze_command_queue_flags_t qflags = 0;
            if (pfn_imm_get_flags(list, &qflags) == ZE_RESULT_SUCCESS) {
                is_in_order = (qflags & ZE_COMMAND_QUEUE_FLAG_IN_ORDER) != 0;
            }
        } else if (!is_immediate && pfn_list_get_flags) {
            ze_command_list_flags_t lflags = 0;
            if (pfn_list_get_flags(list, &lflags) == ZE_RESULT_SUCCESS) {
                is_in_order = (lflags & ZE_COMMAND_LIST_FLAG_IN_ORDER) != 0;
            }
        }
    }

    *flags |= is_in_order ? stream_flags::in_order : stream_flags::out_of_order;

    // Note: ze_command_list_handle_t doesn't have a property of being profiled,
    // it's indicated by the user directly.
    if (profiling) {
#ifdef DNNL_EXPERIMENTAL_PROFILING
        *flags |= stream_flags::profiling;
#endif
    }

    return status::success;
}

status_t stream_impl_t::copy(const impl::memory_storage_t &src,
        const impl::memory_storage_t &dst, size_t size,
        const xpu::event_t &deps, xpu::event_t &out_dep) {
    if (size == 0) return status::success;

    const auto &ze_deps = event_t::from(deps);
    ze_event_handle_t out_event = nullptr;
    {
        // Hold `list_mutex()` continuously across event creation and append so
        // a concurrent `wait()` cannot reclaim `out_event` before submission.
        std::lock_guard<std::mutex> guard(list_mutex());
        out_event = create_event();
        ZE_CHECK(ze::zeCommandListAppendMemoryCopy(list(), dst.data_handle(),
                src.data_handle(), size, out_event, ze_deps.size(),
                ze_deps.data()));
    }
    if (out_event) event_t::from(out_dep) = event_t(out_event);

    return status::success;
}

status_t stream_impl_t::fill(const impl::memory_storage_t &dst, uint8_t pattern,
        size_t size, const xpu::event_t &deps, xpu::event_t &out_dep) {
    if (size == 0) return status::success;

    const auto &ze_deps = event_t::from(deps);
    ze_event_handle_t out_event = nullptr;
    {
        // Hold `list_mutex()` continuously across event creation and append so
        // a concurrent `wait()` cannot reclaim `out_event` before submission.
        std::lock_guard<std::mutex> guard(list_mutex());
        out_event = create_event();
        ZE_CHECK(ze::zeCommandListAppendMemoryFill(list(), dst.data_handle(),
                &pattern, sizeof(pattern), size, out_event, ze_deps.size(),
                ze_deps.data()));
    }
    if (out_event) event_t::from(out_dep) = event_t(out_event);

    return status::success;
}

} // namespace ze
} // namespace xpu
} // namespace impl
} // namespace dnnl

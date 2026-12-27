#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace bitnet {

class ThreadPool {
public:
    explicit ThreadPool(std::size_t total_threads = 1) {
        resize(total_threads);
    }

    ~ThreadPool() {
        stop_workers();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t num_threads() const noexcept {
        return total_threads_;
    }

    void resize(std::size_t total_threads) {
        const std::size_t target = total_threads == 0 ? 1 : total_threads;
        if (target == total_threads_) {
            return;
        }
        stop_workers();
        total_threads_ = target;
        if (total_threads_ <= 1) {
            return;
        }
        stop_ = false;
        generation_ = 0;
        workers_.reserve(total_threads_ - 1);
        for (std::size_t i = 1; i < total_threads_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    template <typename Fn>
    void parallel_for(std::size_t total_items, std::size_t min_items_per_thread, Fn&& fn,
                      std::size_t max_threads = 0) {
        if (total_items == 0) {
            return;
        }
        const std::size_t cap = (max_threads == 0)
            ? total_threads_
            : std::min<std::size_t>(max_threads, total_threads_);
        if (cap <= 1 || total_items < min_items_per_thread) {
            fn(0, total_items);
            return;
        }
        const std::size_t active = std::min<std::size_t>(cap, total_items);
        if (active <= 1) {
            fn(0, total_items);
            return;
        }

        const std::size_t chunk = (total_items + active - 1) / active;
        struct Context {
            Fn* func;
            std::size_t total;
            std::size_t chunk_sz;
        } ctx{&fn, total_items, chunk};

        auto invoke = [](void* raw, std::size_t tid) {
            auto* c = static_cast<Context*>(raw);
            const std::size_t begin = tid * c->chunk_sz;
            if (begin >= c->total) {
                return;
            }
            const std::size_t end = std::min<std::size_t>(begin + c->chunk_sz, c->total);
            (*c->func)(begin, end);
        };

        {
            std::lock_guard<std::mutex> lk(mu_);
            task_fn_ = invoke;
            task_ctx_ = &ctx;
            active_workers_ = active - 1;
            pending_.store(active - 1, std::memory_order_relaxed);
            first_error_ = nullptr;
            ++generation_;
        }
        cv_start_.notify_all();

        std::exception_ptr main_error;
        try {
            invoke(&ctx, 0);
        } catch (...) {
            main_error = std::current_exception();
        }

        if (pending_.load(std::memory_order_acquire) != 0) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() {
                return pending_.load(std::memory_order_acquire) == 0;
            });
        }

        std::exception_ptr err = main_error ? main_error : first_error_;
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_fn_ = nullptr;
            task_ctx_ = nullptr;
            first_error_ = nullptr;
        }
        if (err) {
            std::rethrow_exception(err);
        }
    }

    static ThreadPool& shared(std::size_t total_threads) {
        static std::mutex init_mu;
        static ThreadPool pool(1);
        std::lock_guard<std::mutex> lk(init_mu);
        if (total_threads > pool.num_threads()) {
            pool.resize(total_threads);
        }
        return pool;
    }

private:
    using TaskFn = void (*)(void*, std::size_t);

    void worker_loop(std::size_t tid) {
        std::size_t seen_gen = 0;
        for (;;) {
            TaskFn fn = nullptr;
            void* ctx = nullptr;
            bool should_run = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
                if (stop_) {
                    return;
                }
                seen_gen = generation_;
                if (tid <= active_workers_) {
                    fn = task_fn_;
                    ctx = task_ctx_;
                    should_run = true;
                }
            }
            if (!should_run) {
                continue;
            }
            try {
                fn(ctx, tid);
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu_);
                if (!first_error_) {
                    first_error_ = std::current_exception();
                }
            }
            if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }

    void stop_workers() {
        if (workers_.empty()) {
            total_threads_ = 1;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) {
                w.join();
            }
        }
        workers_.clear();
        total_threads_ = 1;
    }

    std::size_t total_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::size_t generation_ = 0;
    std::size_t active_workers_ = 0;
    std::atomic<std::size_t> pending_{0};
    TaskFn task_fn_ = nullptr;
    void* task_ctx_ = nullptr;
    std::exception_ptr first_error_;
    bool stop_ = false;
};

}

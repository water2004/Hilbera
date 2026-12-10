#pragma once

#include <algorithm>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace hb {

// Runtime transactions normally acquire all known owners in this total order.
// A Python callback may discover a different Runtime while already holding one;
// an inverse acquisition is then allowed only when it succeeds immediately.
// Blocking edges therefore always increase in order, so a reentrant callback
// cannot introduce a cycle between otherwise independent numerical executions.
class RuntimeMutex {
    std::recursive_mutex mutex_;
    struct Held { RuntimeMutex* mutex; std::size_t count; };
    inline static thread_local std::vector<Held> held_;

    auto found() noexcept {
        return std::find_if(held_.begin(),held_.end(),[&](const Held& item){return item.mutex==this;});
    }
    void record() {
        auto entry=found();
        if(entry!=held_.end())++entry->count;
        else {
            try {held_.push_back({this,1});}
            catch(...) {mutex_.unlock();throw;}
        }
    }
public:
    RuntimeMutex() = default;
    RuntimeMutex(const RuntimeMutex&) = delete;
    RuntimeMutex& operator=(const RuntimeMutex&) = delete;
    bool owned_by_current_thread() noexcept { return found()!=held_.end(); }

    void lock() {
        // Inner kernels share the outer transaction. Keep logical recursion
        // in the thread-local owner record instead of entering the platform
        // recursive mutex again for every numerical primitive.
        auto entry=found();
        if(entry!=held_.end()){++entry->count;return;}
        const bool ordered=std::all_of(held_.begin(),held_.end(),[&](const Held& item) {
            return std::less<const RuntimeMutex*>{}(item.mutex,this);
        });
        if(ordered)mutex_.lock();
        else if(!mutex_.try_lock())
            throw std::runtime_error("cross-Runtime callback lock conflict; finish the other Runtime operation before reentering it");
        record();
    }
    bool try_lock() {
        auto entry=found();
        if(entry!=held_.end()){++entry->count;return true;}
        if(!mutex_.try_lock())return false;
        record();return true;
    }
    void unlock() noexcept {
        auto entry=found();
        if(entry!=held_.end()){
            if(--entry->count)return;
            held_.erase(entry);
        }
        mutex_.unlock();
    }
};

// This RAII object owns only locks; callers retain Runtime objects or their
// Contexts for the transaction. No process-wide numerical mutex is introduced.
class RuntimeTransaction {
    std::unique_lock<RuntimeMutex> single_;
    std::vector<std::unique_lock<RuntimeMutex>> locks_;
public:
    explicit RuntimeTransaction(RuntimeMutex& mutex,std::vector<RuntimeMutex*> additional = {}) {
        if(additional.empty()) {
            if(!mutex.owned_by_current_thread())single_=std::unique_lock<RuntimeMutex>(mutex);
            return;
        }
        additional.push_back(&mutex);
        std::sort(additional.begin(),additional.end(),std::less<RuntimeMutex*>{});
        additional.erase(std::unique(additional.begin(),additional.end()),additional.end());
        locks_.reserve(additional.size());
        for(auto* item:additional)if(!item->owned_by_current_thread())locks_.emplace_back(*item);
    }
    explicit RuntimeTransaction(std::vector<RuntimeMutex*> mutexes) {
        std::sort(mutexes.begin(),mutexes.end(),std::less<RuntimeMutex*>{});
        mutexes.erase(std::unique(mutexes.begin(),mutexes.end()),mutexes.end());
        locks_.reserve(mutexes.size());
        for(auto* mutex:mutexes)if(!mutex->owned_by_current_thread())locks_.emplace_back(*mutex);
    }
    RuntimeTransaction(std::initializer_list<RuntimeMutex*> mutexes)
        :RuntimeTransaction(std::vector<RuntimeMutex*>(mutexes)) {}
    RuntimeTransaction(const RuntimeTransaction&) = delete;
    RuntimeTransaction& operator=(const RuntimeTransaction&) = delete;
};

} // namespace hb

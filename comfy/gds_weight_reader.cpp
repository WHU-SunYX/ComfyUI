#include <cuda_runtime_api.h>
#include <cufile.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

constexpr size_t block_bytes = 4096;
constexpr size_t staging_bytes = 16 * 1024 * 1024;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct ReadCounts {
    uint64_t cufile_reads;
    uint64_t cufile_bytes;
    uint64_t eof_host_bytes;
    uint64_t cuda_waits;
    double cufile_seconds;
    double d2d_cuda_seconds;
    double cuda_wait_seconds;
};

struct PrefetchRange {
    int64_t file_offset;
    size_t bytes;
    size_t buffer_offset;
};

struct PrefetchUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct StagingSlot {
    void *buffer = nullptr;
    cudaEvent_t copy_start = nullptr;
    cudaEvent_t copy_done = nullptr;
    bool registered = false;
    bool pending = false;
};

void check_cuda(cudaError_t result, const char *operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

void check_cufile(CUfileError_t result, const char *operation) {
    if (result.err != CU_FILE_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + CUFILE_ERRSTR(result.err));
    }
}

class Reader {
public:
    explicit Reader(bool double_buffer) : slot_count_(double_buffer ? 2 : 1) {}

    ~Reader() {
        pool_.reset();
        drain_after_error();
        if (prefetch_buffer_) {
            cuFileBufDeregister(prefetch_buffer_);
            cudaFree(prefetch_buffer_);
        }
        for (auto &slot : slots_) {
            if (slot.registered) {
                cuFileBufDeregister(slot.buffer);
            }
            if (slot.copy_start) {
                cudaEventDestroy(slot.copy_start);
            }
            if (slot.copy_done) {
                cudaEventDestroy(slot.copy_done);
            }
            if (slot.buffer) {
                cudaFree(slot.buffer);
            }
        }
        if (handle_) {
            cuFileHandleDeregister(handle_);
        }
        if (direct_fd_ >= 0) {
            close(direct_fd_);
        }
        if (tail_fd_ >= 0) {
            close(tail_fd_);
        }
        if (owns_driver_) {
            cuFileDriverClose();
        }
    }

    void open_file(int source_fd) {
        struct stat file_stat {};
        if (fstat(source_fd, &file_stat) < 0) {
            throw std::system_error(errno, std::generic_category(), "fstat weight file");
        }
        if (!S_ISREG(file_stat.st_mode)) {
            throw std::runtime_error("GDS weight source must be a regular file");
        }
        file_size_ = file_stat.st_size;
        const auto fd_path = "/proc/self/fd/" + std::to_string(source_fd);
        direct_fd_ = open(fd_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (direct_fd_ < 0) {
            throw std::system_error(errno, std::generic_category(), "open weight file with O_DIRECT");
        }
        if (file_size_ % block_bytes != 0) {
            tail_fd_ = open(fd_path.c_str(), O_RDONLY | O_CLOEXEC);
            if (tail_fd_ < 0) {
                throw std::system_error(errno, std::generic_category(), "open partial EOF block");
            }
        }

        const auto set_compat = cuFileSetParameterBool(CUFILE_PARAM_PROPERTIES_ALLOW_COMPAT_MODE, false);
        if (set_compat.err != CU_FILE_DRIVER_ALREADY_OPEN) {
            check_cufile(set_compat, "disable cuFile compatibility mode");
            check_cufile(cuFileSetParameterBool(CUFILE_PARAM_FORCE_COMPAT_MODE, false), "disable forced compatibility");
            check_cufile(cuFileDriverOpen(), "cuFileDriverOpen");
            owns_driver_ = true;
        }
        bool allow_compat = true;
        bool force_compat = true;
        check_cufile(cuFileGetParameterBool(CUFILE_PARAM_PROPERTIES_ALLOW_COMPAT_MODE, &allow_compat), "check cuFile compatibility mode");
        check_cufile(cuFileGetParameterBool(CUFILE_PARAM_FORCE_COMPAT_MODE, &force_compat), "check forced compatibility");
        if (allow_compat || force_compat) {
            throw std::runtime_error("A cuFile driver with compatibility mode enabled is already open");
        }

        CUfileDescr_t desc {};
        desc.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
        desc.handle.fd = direct_fd_;
        check_cufile(cuFileHandleRegister(&handle_, &desc), "cuFileHandleRegister");
        for (size_t i = 0; i < slot_count_; ++i) {
            auto &slot = slots_[i];
            check_cuda(cudaMalloc(&slot.buffer, staging_bytes), "allocate CUDA GDS staging buffer");
            check_cufile(cuFileBufRegister(slot.buffer, staging_bytes, 0), "cuFileBufRegister");
            slot.registered = true;
            check_cuda(cudaEventCreate(&slot.copy_start), "create GDS copy start event");
            check_cuda(cudaEventCreateWithFlags(&slot.copy_done, cudaEventBlockingSync), "create GDS copy completion event");
        }
    }

    void read(int64_t offset, size_t bytes, void *target, cudaStream_t stream) {
        if (offset < 0 || offset > file_size_ || bytes > static_cast<size_t>(file_size_ - offset)) {
            throw std::runtime_error("Weight slice extends outside its originating file");
        }
        auto *output = static_cast<unsigned char *>(target);
        const int64_t aligned_end = file_size_ - file_size_ % block_bytes;
        while (bytes && offset < aligned_end) {
            const auto prefix = static_cast<size_t>(offset % block_bytes);
            const auto start = offset - static_cast<int64_t>(prefix);
            const auto window = std::min(staging_bytes, static_cast<size_t>(aligned_end - start));
            const auto payload = std::min(bytes, window - prefix);
            const auto io_bytes = (prefix + payload + block_bytes - 1) / block_bytes * block_bytes;
            auto &slot = slots_[next_slot_];
            finish_copy(slot);
            read_direct(slot.buffer, start, io_bytes, 0, counts_);
            const auto *payload_start = static_cast<const unsigned char *>(slot.buffer) + prefix;
            check_cuda(cudaEventRecord(slot.copy_start, stream), "record GDS copy start");
            const auto copied = cudaMemcpyAsync(output, payload_start, payload, cudaMemcpyDeviceToDevice, stream);
            if (copied != cudaSuccess) {
                cudaStreamSynchronize(stream);
                check_cuda(copied, "copy GDS payload to weight");
            }
            const auto recorded = cudaEventRecord(slot.copy_done, stream);
            if (recorded != cudaSuccess) {
                cudaStreamSynchronize(stream);
                check_cuda(recorded, "record GDS copy completion");
            }
            slot.pending = true;
            if (slot_count_ == 1) {
                wait_stream(stream);
                finish_copy(slot);
            }
            next_slot_ = (next_slot_ + 1) % slot_count_;
            bytes -= payload;
            offset += payload;
            output += payload;
        }
        if (bytes) {
            read_tail(offset, bytes, output, stream);
            counts_.eof_host_bytes += bytes;
        }
    }

    void allocate_prefetch(size_t bytes) {
        if (prefetch_buffer_ || !bytes || bytes % block_bytes) {
            throw std::runtime_error("Invalid GDS block buffer allocation");
        }
        void *buffer = nullptr;
        const auto allocation = cudaMalloc(&buffer, bytes);
        if (allocation == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            throw PrefetchUnavailable("not enough GPU memory for the GDS block buffer");
        }
        check_cuda(allocation, "allocate CUDA GDS block buffer");
        const auto status = cuFileBufRegister(buffer, bytes, 0);
        if (status.err != CU_FILE_SUCCESS) {
            check_cuda(cudaFree(buffer), "release unregistered GDS block buffer");
            throw PrefetchUnavailable(std::string("register GDS block buffer: ") + CUFILE_ERRSTR(status.err));
        }
        prefetch_buffer_ = buffer;
        prefetch_bytes_ = bytes;
    }

    void configure_prefetch(size_t threads, size_t io_bytes) {
        if (!prefetch_buffer_ || !threads || threads > 128 || !io_bytes || io_bytes % block_bytes) {
            throw std::runtime_error("Invalid GDS block prefetch configuration");
        }
        std::unique_ptr<PrefetchPool> pool;
        if (threads > 1) {
            int device;
            check_cuda(cudaGetDevice(&device), "get GDS prefetch device");
            pool = std::make_unique<PrefetchPool>(*this);
            pool->start(threads - 1, device);
        }
        pool_ = std::move(pool);
        prefetch_io_bytes_ = io_bytes;
    }

    void prefetch(const PrefetchRange *ranges, size_t count, ReadCounts &counts) const {
        const int64_t aligned_end = file_size_ - file_size_ % block_bytes;
        size_t previous_end = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto &range = ranges[i];
            if (!prefetch_buffer_ || range.file_offset < 0 || range.file_offset > aligned_end ||
                    range.file_offset % block_bytes || range.buffer_offset % block_bytes ||
                    !range.bytes || range.bytes % block_bytes ||
                    range.bytes > static_cast<size_t>(aligned_end - range.file_offset) ||
                    range.buffer_offset > prefetch_bytes_ || range.bytes > prefetch_bytes_ - range.buffer_offset) {
                throw std::runtime_error("GDS block prefetch range is invalid or out of bounds");
            }
            // Each plan (or individual ring segment) is packed in destination order.
            if (pool_ && range.buffer_offset < previous_end) {
                throw std::runtime_error("GDS parallel prefetch destinations overlap or are out of order");
            }
            previous_end = range.buffer_offset + range.bytes;
        }
        if (pool_ && count && (count > 1 || ranges[0].bytes > prefetch_io_bytes_)) {
            pool_->run(ranges, count, counts);
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            const auto &range = ranges[i];
            for (size_t done = 0; done < range.bytes;) {
                const size_t chunk = std::min(prefetch_io_bytes_, range.bytes - done);
                read_direct(prefetch_buffer_, range.file_offset + static_cast<int64_t>(done),
                            chunk, range.buffer_offset + done, counts);
                done += chunk;
            }
        }
    }

    void copy_prefetched(size_t offset, size_t bytes, void *target, cudaStream_t stream) const {
        if (!prefetch_buffer_ || offset > prefetch_bytes_ || bytes > prefetch_bytes_ - offset) {
            throw std::runtime_error("GDS block copy is out of bounds");
        }
        const auto *source = static_cast<const unsigned char *>(prefetch_buffer_) + offset;
        check_cuda(cudaMemcpyAsync(target, source, bytes, cudaMemcpyDeviceToDevice, stream), "copy prefetched GDS weight");
    }

    void release_prefetch() {
        if (!prefetch_buffer_) {
            return;
        }
        pool_.reset();
        prefetch_io_bytes_ = staging_bytes;
        check_cufile(cuFileBufDeregister(prefetch_buffer_), "deregister GDS block buffer");
        auto *buffer = prefetch_buffer_;
        prefetch_buffer_ = nullptr;
        prefetch_bytes_ = 0;
        check_cuda(cudaFree(buffer), "release GDS block buffer");
    }

    void finish() {
        for (auto &slot : slots_) {
            finish_copy(slot);
        }
    }

    void drain_after_error() noexcept {
        for (auto &slot : slots_) {
            if (slot.pending) {
                cudaEventSynchronize(slot.copy_done);
                slot.pending = false;
            }
        }
    }

    const ReadCounts &counts() const { return counts_; }

private:
    // One coordinator per reader submits a whole block or segment at a time.
    // It participates in I/O and returns only after every helper has drained.
    struct PrefetchPool {
        explicit PrefetchPool(const Reader &reader) : reader(reader) {}

        void start(size_t helpers, int device) {
            workers.reserve(helpers);
            for (size_t i = 0; i < helpers; ++i) {
                workers.emplace_back([this, device] {
                    const auto status = cudaSetDevice(device);
                    size_t seen = 0;
                    std::unique_lock<std::mutex> lock(mutex);
                    for (;;) {
                        wake.wait(lock, [&] { return stopping || generation != seen; });
                        if (stopping) {
                            return;
                        }
                        seen = generation;
                        read_chunks(lock, status);
                        if (--pending == 0) {
                            drained.notify_one();
                        }
                    }
                });
            }
        }

        ~PrefetchPool() {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stopping = true;
            }
            wake.notify_all();
            for (auto &worker : workers) {
                worker.join();
            }
        }

        void run(const PrefetchRange *ranges, size_t count, ReadCounts &counts) {
            std::unique_lock<std::mutex> lock(mutex);
            cursor = ranges;
            end = ranges + count;
            offset = 0;
            total = {};
            failure = nullptr;
            pending = workers.size();
            ++generation;
            wake.notify_all();
            read_chunks(lock, cudaSuccess);
            drained.wait(lock, [&] { return pending == 0; });
            cursor = end = nullptr;
            counts.cufile_reads += total.cufile_reads;
            counts.cufile_bytes += total.cufile_bytes;
            counts.cufile_seconds += total.cufile_seconds;
            if (failure) {
                std::rethrow_exception(failure);
            }
        }

        void read_chunks(std::unique_lock<std::mutex> &lock, cudaError_t device_status) {
            ReadCounts local {};
            try {
                check_cuda(device_status, "set GDS prefetch worker device");
                while (!failure && cursor != end) {
                    const auto file_offset = cursor->file_offset + static_cast<int64_t>(offset);
                    const auto buffer_offset = cursor->buffer_offset + offset;
                    const auto bytes = std::min(reader.prefetch_io_bytes_, cursor->bytes - offset);
                    offset += bytes;
                    if (offset == cursor->bytes) {
                        ++cursor;
                        offset = 0;
                    }
                    lock.unlock();
                    reader.read_direct(reader.prefetch_buffer_, file_offset, bytes, buffer_offset, local);
                    lock.lock();
                }
            } catch (...) {
                if (!lock.owns_lock()) {
                    lock.lock();
                }
                if (!failure) {
                    failure = std::current_exception();
                }
            }
            total.cufile_reads += local.cufile_reads;
            total.cufile_bytes += local.cufile_bytes;
            total.cufile_seconds += local.cufile_seconds;
        }

        const Reader &reader;
        std::vector<std::thread> workers;
        std::mutex mutex;
        std::condition_variable wake, drained;
        size_t generation = 0, pending = 0;
        bool stopping = false;
        const PrefetchRange *cursor = nullptr, *end = nullptr;
        size_t offset = 0;
        ReadCounts total {};
        std::exception_ptr failure;
    };

    void read_direct(void *buffer, int64_t offset, size_t bytes, size_t buffer_offset, ReadCounts &counts) const {
        const auto start = Clock::now();
        const auto got = cuFileRead(handle_, buffer, bytes, offset, static_cast<off_t>(buffer_offset));
        const int read_errno = errno;
        counts.cufile_seconds += seconds_since(start);
        if (got == -1) {
            throw std::system_error(read_errno, std::generic_category(), "cuFileRead");
        }
        if (got < 0) {
            throw std::runtime_error(std::string("cuFileRead: ") + CUFILE_ERRSTR(static_cast<int>(got)));
        }
        if (static_cast<size_t>(got) != bytes) {
            throw std::runtime_error("Short cuFileRead: got " + std::to_string(got) + " of " + std::to_string(bytes) + " bytes");
        }
        ++counts.cufile_reads;
        counts.cufile_bytes += bytes;
    }

    void wait_stream(cudaStream_t stream) {
        const auto start = Clock::now();
        const auto status = cudaStreamSynchronize(stream);
        ++counts_.cuda_waits;
        counts_.cuda_wait_seconds += seconds_since(start);
        check_cuda(status, "finish GDS weight copy");
    }

    void finish_copy(StagingSlot &slot) {
        if (!slot.pending) {
            return;
        }
        auto status = cudaEventQuery(slot.copy_done);
        if (status == cudaErrorNotReady) {
            const auto start = Clock::now();
            status = cudaEventSynchronize(slot.copy_done);
            ++counts_.cuda_waits;
            counts_.cuda_wait_seconds += seconds_since(start);
        }
        check_cuda(status, "wait for GDS staging slot");
        slot.pending = false;
        float milliseconds = 0;
        check_cuda(cudaEventElapsedTime(&milliseconds, slot.copy_start, slot.copy_done), "time GDS weight copy");
        counts_.d2d_cuda_seconds += milliseconds / 1000.0;
    }

    void read_tail(int64_t offset, size_t bytes, unsigned char *output, cudaStream_t stream) {
        std::array<unsigned char, block_bytes> tail;
        size_t done = 0;
        while (done < bytes) {
            const auto got = pread(tail_fd_, tail.data() + done, bytes - done, offset + done);
            if (got < 0 && errno == EINTR) {
                continue;
            }
            if (got < 0) {
                throw std::system_error(errno, std::generic_category(), "read partial EOF block");
            }
            if (got == 0) {
                throw std::runtime_error("Short read in partial EOF block");
            }
            done += got;
        }
        check_cuda(cudaMemcpyAsync(output, tail.data(), bytes, cudaMemcpyHostToDevice, stream), "copy partial EOF block");
        wait_stream(stream);
    }

    int direct_fd_ = -1;
    int tail_fd_ = -1;
    int64_t file_size_ = 0;
    CUfileHandle_t handle_ = nullptr;
    bool owns_driver_ = false;
    void *prefetch_buffer_ = nullptr;
    size_t prefetch_bytes_ = 0;
    size_t prefetch_io_bytes_ = staging_bytes;
    std::unique_ptr<PrefetchPool> pool_;
    std::array<StagingSlot, 2> slots_;
    const size_t slot_count_;
    size_t next_slot_ = 0;
    ReadCounts counts_ {};
};

} // namespace

extern "C" int comfy_gds_abi_version() { return 2; }

extern "C" void *comfy_gds_open(int source_fd, int double_buffer, char *error, size_t error_bytes) {
    try {
        auto reader = std::make_unique<Reader>(double_buffer != 0);
        reader->open_file(source_fd);
        return reader.release();
    } catch (const std::exception &e) {
        std::snprintf(error, error_bytes, "%s", e.what());
        return nullptr;
    }
}

extern "C" int comfy_gds_read(void *reader, int64_t offset, size_t bytes, void *target, void *stream,
                             char *error, size_t error_bytes) {
    auto &gds = *static_cast<Reader *>(reader);
    try {
        gds.read(offset, bytes, target, static_cast<cudaStream_t>(stream));
        return 0;
    } catch (const std::exception &e) {
        gds.drain_after_error();
        std::snprintf(error, error_bytes, "%s", e.what());
        return -1;
    }
}

extern "C" int comfy_gds_finish(void *reader, ReadCounts *counts, char *error, size_t error_bytes) {
    auto &gds = *static_cast<Reader *>(reader);
    int status = 0;
    try {
        gds.finish();
    } catch (const std::exception &e) {
        gds.drain_after_error();
        std::snprintf(error, error_bytes, "%s", e.what());
        status = -1;
    }
    *counts = gds.counts();
    return status;
}

extern "C" void comfy_gds_close(void *reader) {
    delete static_cast<Reader *>(reader);
}

extern "C" int comfy_gds_allocate_prefetch(void *reader, size_t bytes, char *error, size_t error_bytes) {
    try {
        static_cast<Reader *>(reader)->allocate_prefetch(bytes);
        return 0;
    } catch (const PrefetchUnavailable &e) {
        std::snprintf(error, error_bytes, "%s", e.what());
        return 1;
    } catch (const std::exception &e) {
        std::snprintf(error, error_bytes, "%s", e.what());
        return -1;
    }
}

extern "C" int comfy_gds_configure_prefetch(void *reader, size_t threads, size_t io_bytes,
                                            char *error, size_t error_bytes) {
    try {
        static_cast<Reader *>(reader)->configure_prefetch(threads, io_bytes);
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, error_bytes, "%s", e.what());
        return -1;
    }
}

extern "C" int comfy_gds_prefetch(void *reader, const PrefetchRange *ranges, size_t count,
                                  ReadCounts *counts, char *error, size_t error_bytes) {
    try {
        static_cast<Reader *>(reader)->prefetch(ranges, count, *counts);
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, error_bytes, "%s", e.what());
        return -1;
    }
}

extern "C" int comfy_gds_copy_prefetched(void *reader, size_t offset, size_t bytes, void *target, void *stream,
                                         char *error, size_t error_bytes) {
    try {
        static_cast<Reader *>(reader)->copy_prefetched(offset, bytes, target, static_cast<cudaStream_t>(stream));
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, error_bytes, "%s", e.what());
        return -1;
    }
}

extern "C" int comfy_gds_release_prefetch(void *reader, char *error, size_t error_bytes) {
    try {
        static_cast<Reader *>(reader)->release_prefetch();
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, error_bytes, "%s", e.what());
        return -1;
    }
}

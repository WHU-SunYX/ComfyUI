#include <cuda_runtime_api.h>
#include <cufile.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace {

constexpr size_t block_bytes = 4096;
constexpr size_t staging_bytes = 16 * 1024 * 1024;

struct ReadCounts {
    uint64_t cufile_reads;
    uint64_t cufile_bytes;
    uint64_t eof_host_bytes;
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
    ~Reader() {
        if (registered_) {
            cuFileBufDeregister(staging_);
        }
        if (staging_) {
            cudaFree(staging_);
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
        check_cuda(cudaMalloc(&staging_, staging_bytes), "allocate CUDA GDS staging buffer");
        check_cufile(cuFileBufRegister(staging_, staging_bytes, 0), "cuFileBufRegister");
        registered_ = true;
    }

    void read(int64_t offset, size_t bytes, void *target, cudaStream_t stream, ReadCounts &counts) {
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
            const auto got = cuFileRead(handle_, staging_, io_bytes, start, 0);
            if (got == -1) {
                throw std::system_error(errno, std::generic_category(), "cuFileRead");
            }
            if (got < 0) {
                throw std::runtime_error(std::string("cuFileRead: ") + CUFILE_ERRSTR(static_cast<int>(got)));
            }
            if (static_cast<size_t>(got) != io_bytes) {
                throw std::runtime_error("Short cuFileRead: got " + std::to_string(got) + " of " + std::to_string(io_bytes) + " bytes");
            }
            ++counts.cufile_reads;
            counts.cufile_bytes += io_bytes;
            const auto *payload_start = static_cast<const unsigned char *>(staging_) + prefix;
            check_cuda(cudaMemcpyAsync(output, payload_start, payload, cudaMemcpyDeviceToDevice, stream), "copy GDS payload to weight");
            check_cuda(cudaStreamSynchronize(stream), "finish GDS weight copy");
            bytes -= payload;
            offset += payload;
            output += payload;
        }
        if (bytes) {
            read_tail(offset, bytes, output, stream);
            counts.eof_host_bytes += bytes;
        }
    }

private:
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
        check_cuda(cudaStreamSynchronize(stream), "finish partial EOF copy");
    }

    int direct_fd_ = -1;
    int tail_fd_ = -1;
    int64_t file_size_ = 0;
    CUfileHandle_t handle_ = nullptr;
    void *staging_ = nullptr;
    bool owns_driver_ = false;
    bool registered_ = false;
};

} // namespace

extern "C" void *comfy_gds_open(int source_fd, char *error, size_t error_bytes) {
    try {
        auto reader = std::make_unique<Reader>();
        reader->open_file(source_fd);
        return reader.release();
    } catch (const std::exception &e) {
        std::snprintf(error, error_bytes, "%s", e.what());
        return nullptr;
    }
}

extern "C" int comfy_gds_read(void *reader, int64_t offset, size_t bytes, void *target, void *stream,
                             ReadCounts *counts, char *error, size_t error_bytes) {
    try {
        static_cast<Reader *>(reader)->read(offset, bytes, target, static_cast<cudaStream_t>(stream), *counts);
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, error_bytes, "%s", e.what());
        return -1;
    }
}

extern "C" void comfy_gds_close(void *reader) {
    delete static_cast<Reader *>(reader);
}

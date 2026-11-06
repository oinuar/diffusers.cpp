#pragma once

#include <ggml-backend.h>
#include <stdexcept>

class Tensor;

class Device {
public:
    explicit Device(ggml_backend_dev_t device) : device_(device) {
        if (device_ == nullptr)
            throw std::invalid_argument("'device' is null");
    }

    explicit Device(enum ggml_backend_dev_type type) : Device(ggml_backend_dev_by_type(type)) {}

    explicit Device(const std::string& name) : Device(find_by_name(name)) {}

    ggml_backend_dev_t operator *() const {
        return device_;
    }

    ggml_backend_buffer_type_t buffer_type() const {
        return ggml_backend_dev_buffer_type(device_);
    }

private:
    ggml_backend_dev_t device_;

    static ggml_backend_dev_t find_by_name(const std::string& name) {
        for (auto i = 0; i < ggml_backend_dev_count(); ++i) {
            auto dev = ggml_backend_dev_get(i);

            if (ggml_backend_dev_name(dev) == name)
                return dev;
        }

        throw std::runtime_error("No device " + name + " found");
    }
};

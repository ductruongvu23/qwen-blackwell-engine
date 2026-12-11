#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qbe {

struct TensorInfo {
  std::string file;           // shard path (UTF-8)
  std::string dtype;          // safetensors dtype, e.g. "BF16"
  std::vector<int64_t> shape;
  uint64_t offset = 0;        // absolute byte offset in the shard
  uint64_t nbytes = 0;

  int64_t numel() const;
};

using TensorIndex = std::unordered_map<std::string, TensorInfo>;

// Parses one header (the JSON after the 8-byte length). `base` makes data offsets absolute;
// `data_size` bounds them. Throws std::runtime_error on malformed or inconsistent input.
TensorIndex parse_safetensors_header(const std::string& json, const std::string& file, uint64_t base,
                                     uint64_t data_size);

// Every tensor across all *.safetensors shards in `dir`; duplicate names are an error.
TensorIndex load_safetensors_dir(const std::string& dir);

// Reads a tensor's raw bytes into `out` (resized to nbytes).
void read_tensor(const TensorInfo& t, std::vector<uint8_t>& out);
// Reads bytes [byte_offset, byte_offset + n) of a tensor into `out`.
// shortcut: opens the file per call; fine for a few rows per token, use a kept-open unbuffered handle on the hot path.
void read_tensor_range(const TensorInfo& t, uint64_t byte_offset, uint64_t n, void* out);

}  // namespace qbe

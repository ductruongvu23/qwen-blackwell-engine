#include "core/safetensors.h"

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace fs = std::filesystem;

namespace qbe {
namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("safetensors: " + msg); }

// UTF-8 std::string <-> path, so non-ASCII Windows paths open correctly.
std::string utf8(const fs::path& p) { auto s = p.u8string(); return {s.begin(), s.end()}; }
fs::path from_utf8(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }

int dtype_size(const std::string& d) {
  if (d == "BF16" || d == "F16" || d == "I16" || d == "U16") return 2;
  if (d == "F32" || d == "I32" || d == "U32") return 4;
  if (d == "F64" || d == "I64" || d == "U64") return 8;
  if (d == "U8" || d == "I8" || d == "BOOL" || d == "F8_E4M3" || d == "F8_E5M2") return 1;
  return 0;  // unknown: size check skipped
}

// Minimal JSON reader for safetensors headers: objects, arrays, strings, integers, literals.
struct Json {
  const std::string& s;
  size_t i = 0;

  void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i; }
  char peek() { ws(); if (i >= s.size()) fail("unexpected end of header"); return s[i]; }
  void expect(char c) { if (peek() != c) fail(std::string("expected '") + c + "' at byte " + std::to_string(i)); ++i; }
  bool accept(char c) { if (peek() == c) { ++i; return true; } return false; }

  std::string str() {
    expect('"');
    std::string out;
    while (true) {
      if (i >= s.size()) fail("unterminated string");
      char c = s[i++];
      if (c == '"') return out;
      if (c == '\\') {
        if (i >= s.size()) fail("bad escape");
        char e = s[i++];
        switch (e) {
          case 'n': out += '\n'; break;
          case 't': out += '\t'; break;
          case 'r': out += '\r'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case 'u': if (i + 4 > s.size()) fail("bad \\u escape"); i += 4; out += '?'; break;  // names are ASCII
          default: out += e;
        }
      } else {
        out += c;
      }
    }
  }

  int64_t integer() {
    ws();
    size_t start = i;
    if (i < s.size() && s[i] == '-') ++i;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    if (i == start || (i == start + 1 && s[start] == '-')) fail("expected integer at byte " + std::to_string(start));
    return std::stoll(s.substr(start, i - start));
  }

  void skip() {  // any value, used for __metadata__ and unknown keys
    char c = peek();
    if (c == '{') { ++i; if (accept('}')) return; do { str(); expect(':'); skip(); } while (accept(',')); expect('}'); }
    else if (c == '[') { ++i; if (accept(']')) return; do { skip(); } while (accept(',')); expect(']'); }
    else if (c == '"') str();
    else { while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i; }
  }

  std::vector<int64_t> int_array() {
    std::vector<int64_t> v;
    expect('[');
    if (accept(']')) return v;
    do { v.push_back(integer()); } while (accept(','));
    expect(']');
    return v;
  }
};

}  // namespace

int64_t TensorInfo::numel() const {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

TensorIndex parse_safetensors_header(const std::string& json, const std::string& file, uint64_t base,
                                     uint64_t data_size) {
  TensorIndex out;
  Json p{json};
  p.expect('{');
  if (p.accept('}')) return out;
  do {
    std::string name = p.str();
    p.expect(':');
    if (name == "__metadata__") { p.skip(); continue; }
    TensorInfo t;
    t.file = file;
    std::vector<int64_t> offs;
    p.expect('{');
    do {
      std::string key = p.str();
      p.expect(':');
      if (key == "dtype") t.dtype = p.str();
      else if (key == "shape") t.shape = p.int_array();
      else if (key == "data_offsets") offs = p.int_array();
      else p.skip();
    } while (p.accept(','));
    p.expect('}');
    if (t.dtype.empty() || offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0] || (uint64_t)offs[1] > data_size)
      fail(name + ": bad dtype or data_offsets in " + file);
    for (int64_t d : t.shape) if (d < 0) fail(name + ": negative dimension");
    t.offset = base + (uint64_t)offs[0];
    t.nbytes = (uint64_t)(offs[1] - offs[0]);
    int ds = dtype_size(t.dtype);
    if (ds && (uint64_t)t.numel() * ds != t.nbytes) fail(name + ": shape and dtype do not match byte range");
    if (!out.emplace(name, std::move(t)).second) fail(name + ": duplicated in header");
  } while (p.accept(','));
  p.expect('}');
  return out;
}

TensorIndex load_safetensors_dir(const std::string& dir) {
  TensorIndex all;
  int shards = 0;
  for (const auto& entry : fs::directory_iterator(from_utf8(dir))) {
    if (entry.path().extension() != ".safetensors") continue;
    ++shards;
    const uint64_t fsize = entry.file_size();
    std::ifstream f(entry.path(), std::ios::binary);
    uint64_t n = 0;
    if (!f.read(reinterpret_cast<char*>(&n), 8) || n == 0 || n > (512ull << 20) || 8 + n > fsize)
      fail("bad header length in " + utf8(entry.path()));
    std::string json(n, '\0');
    if (!f.read(json.data(), (std::streamsize)n)) fail("short header in " + utf8(entry.path()));
    for (auto& [name, t] : parse_safetensors_header(json, utf8(entry.path()), 8 + n, fsize - 8 - n))
      if (!all.emplace(name, std::move(t)).second) fail(name + ": duplicated across shards");
  }
  if (!shards) fail("no .safetensors files in " + dir);
  return all;
}

void read_tensor(const TensorInfo& t, std::vector<uint8_t>& out) {
  out.resize(t.nbytes);
  std::ifstream f(from_utf8(t.file), std::ios::binary);
  f.seekg((std::streamoff)t.offset);
  if (!f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)t.nbytes)) fail("short read from " + t.file);
}

void read_tensor_range(const TensorInfo& t, uint64_t byte_offset, uint64_t n, void* out) {
  if (byte_offset > t.nbytes || n > t.nbytes - byte_offset) fail("range outside tensor in " + t.file);
  thread_local std::unordered_map<std::string, std::ifstream> files;  // reopening per read cost ~3 ms per decoded token
  std::ifstream& f = files[t.file];
  if (!f.is_open()) f.open(from_utf8(t.file), std::ios::binary);
  f.clear();
  f.seekg((std::streamoff)(t.offset + byte_offset));
  if (!f.read(static_cast<char*>(out), (std::streamsize)n)) fail("short read from " + t.file);
}

}  // namespace qbe

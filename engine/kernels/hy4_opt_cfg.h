#pragma once
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>

namespace hy4opt {

inline const std::unordered_map<std::string, std::string>& file_map() {
    static const std::unordered_map<std::string, std::string> m = []() {
        std::unordered_map<std::string, std::string> out;
        if (FILE* f = std::fopen("/tmp/hy4_opt.env", "r")) {
            char line[512];
            while (std::fgets(line, sizeof(line), f)) {
                char* s = line;
                while (*s == ' ' || *s == '\t') ++s;
                if (*s == '#' || *s == '\0' || *s == '\n' || *s == '\r') continue;
                char* eq = std::strchr(s, '=');
                if (!eq) continue;
                *eq = '\0';
                char* v = eq + 1;
                size_t len = std::strlen(v);
                while (len > 0 && (v[len - 1] == '\n' || v[len - 1] == '\r' || v[len - 1] == ' ' || v[len - 1] == '\t')) {
                    v[--len] = '\0';
                }
                out[std::string(s)] = std::string(v);
            }
            std::fclose(f);
        }
        return out;
    }();
    return m;
}

inline const char* get(const char* key) {
    if (const char* v = std::getenv(key); v && v[0]) return v;
    const auto& m = file_map();
    auto it = m.find(key);
    if (it != m.end() && !it->second.empty()) return it->second.c_str();
    return nullptr;
}

inline bool get_bool(const char* key, bool def) {
    const char* v = get(key);
    if (!v || !v[0]) return def;
    return !(v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F');
}

inline int get_int(const char* key, int def) {
    const char* v = get(key);
    return (v && v[0]) ? std::atoi(v) : def;
}

inline double get_double(const char* key, double def) {
    const char* v = get(key);
    return (v && v[0]) ? std::atof(v) : def;
}

} // namespace hy4opt


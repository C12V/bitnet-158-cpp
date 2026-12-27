#pragma once

#include "bitnet/transformer.hpp"

#include <string>

namespace bitnet {

void save_model(const BitNetModel& model, const std::string& path);
BitNetModel load_model(const std::string& path);

}

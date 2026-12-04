#pragma once

#include "image_preprocess.hpp"

class QString;

namespace picmind::chinese_clip {

DecodedImage decodeImage(const QString& path);

}  // namespace picmind::chinese_clip

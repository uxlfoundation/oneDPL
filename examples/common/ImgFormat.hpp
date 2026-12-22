//==============================================================
// Copyright © 2020 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#ifndef _EXAMPLES_COMMON_IMGFORMAT_HPP
#define _EXAMPLES_COMMON_IMGFORMAT_HPP

#include "ImgPixel.hpp"

#include <cstring>
#include <fstream>
#include <vector>

using namespace std;

namespace ImgFormat {

// struct to store an image in BMP format
struct BMP {
 private:
  using FileHeader = struct {
    // not from specification
    // was added for alignment
    // store size of rest of the fields
    uint16_t sizeRest;  // file header size in bytes

    uint16_t type;
    uint32_t size;  // file size in bytes
    uint32_t reserved;
    uint32_t offBits;  // cumulative header size in bytes
  };

  using InfoHeader = struct {
    // from specification
    // store size of rest of the fields
    uint32_t size;  // info header size in bytes

    int32_t width;   // image width in pixels
    int32_t height;  // image height in pixels
    uint16_t planes;
    uint16_t bitCount;      // color depth
    uint32_t compression;   // compression
    uint32_t sizeImage;     // image map size in bytes
    int32_t xPelsPerMeter;  // pixel per metre (y axis)
    int32_t yPelsPerMeter;  // pixel per metre (y axis)
    uint32_t clrUsed;       // color palette (0 is default)
    uint32_t clrImportant;
  };

  FileHeader _fileHeader;
  InfoHeader _infoHeader;

 public:
  BMP(int32_t width, int32_t height) noexcept { reset(width, height); }

  void reset(int32_t width, int32_t height) noexcept {
    _fileHeader.sizeRest = 14;  // file header size in bytes
    _infoHeader.size = 40;      // info header size in bytes

    uint32_t padSize = (4 - (width * sizeof(ImgPixel)) % 4) % 4;
    uint32_t mapSize = width * height * sizeof(ImgPixel) + height * padSize;
    uint32_t allSize = mapSize + _fileHeader.sizeRest + _infoHeader.size;

    _fileHeader.type = 0x4d42;
    _fileHeader.size = allSize;  // file size in bytes
    _fileHeader.reserved = 0;
    _fileHeader.offBits = 54;  // sizeRest + size -> 14 + 40 -> 54

    _infoHeader.width = width;    // image width in pixels
    _infoHeader.height = height;  // image height in pixels
    _infoHeader.planes = 1;
    _infoHeader.bitCount = 32;        // color depth
    _infoHeader.compression = 0;      // compression
    _infoHeader.sizeImage = mapSize;  // image map size in bytes
    _infoHeader.xPelsPerMeter = 0;    // pixel per metre (x axis)
    _infoHeader.yPelsPerMeter = 0;    // pixel per metre (y axis)
    _infoHeader.clrUsed = 0;          // color palette (0 is default)
    _infoHeader.clrImportant = 0;
  }

  template <template <class> class Image, typename Format>
  void write(ofstream& ostream, Image<Format> const& image) const {
    ostream.write(reinterpret_cast<char const*>(&_fileHeader.type),
                  _fileHeader.sizeRest);

    ostream.write(reinterpret_cast<char const*>(&_infoHeader),
                  _infoHeader.size);

    ostream.write(reinterpret_cast<char const*>(image.data()),
                  image.width() * image.height() * sizeof(image.data()[0]));
  }

  // Reads an uncompressed 24- or 32-bit BMP. Rows are kept bottom-up, matching
  // write().
  static bool read(ifstream& istream, int32_t& width, int32_t& height,
                   vector<ImgPixel>& pixels) {
    char fileHeader[14];
    InfoHeader infoHeader;
    if (!istream.read(fileHeader, sizeof(fileHeader)) ||
        !istream.read(reinterpret_cast<char*>(&infoHeader), sizeof(infoHeader)))
      return false;

    uint32_t bytesPerPixel = infoHeader.bitCount / 8;
    if (fileHeader[0] != 'B' || fileHeader[1] != 'M' ||
        infoHeader.compression != 0 || infoHeader.width <= 0 ||
        infoHeader.height == 0 || (bytesPerPixel != 3 && bytesPerPixel != 4))
      return false;

    uint32_t offBits;
    memcpy(&offBits, fileHeader + 10, sizeof(offBits));

    bool topDown = infoHeader.height < 0;
    width = infoHeader.width;
    height = topDown ? -infoHeader.height : infoHeader.height;

    uint32_t rowSize = (width * bytesPerPixel + 3) & ~3u;
    vector<uint8_t> row(rowSize);
    pixels.resize(size_t(width) * height);

    istream.seekg(offBits);
    for (int32_t y = 0; y < height; ++y) {
      if (!istream.read(reinterpret_cast<char*>(row.data()), rowSize))
        return false;
      ImgPixel* dst =
          pixels.data() + size_t(topDown ? height - 1 - y : y) * width;
      for (int32_t x = 0; x < width; ++x) {
        uint8_t const* src = row.data() + x * bytesPerPixel;
        dst[x].set(src[0], src[1], src[2], bytesPerPixel == 4 ? src[3] : 255);
      }
    }
    return true;
  }

  FileHeader const& fileHeader() const noexcept { return _fileHeader; }
  InfoHeader const& infoHeader() const noexcept { return _infoHeader; }
};

}  // namespace ImgFormat

#endif  // _EXAMPLES_COMMON_IMGFORMAT_HPP

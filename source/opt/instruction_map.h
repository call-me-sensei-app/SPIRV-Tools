// Copyright (c) 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef SOURCE_OPT_INSTRUCTION_MAP_H_
#define SOURCE_OPT_INSTRUCTION_MAP_H_

#include <algorithm>
#include <unordered_map>
#include <vector>

#include "source/opt/instruction.h"

namespace spvtools {
namespace opt {

// Maps instructions, by address, to values of type |T|.
//
// A lookup is normally an array access indexed by the unique id of the
// instruction. Distinct instructions can share a unique id, since a copy keeps
// the id of the original, so every slot records the address it belongs to, and
// an instruction that finds its slot taken is kept in a hash map instead. So
// is the null instruction, which is a valid key.
template <typename T>
class InstructionMap {
 public:
  // Returns the value mapped to |inst|, or null if there is none. The pointer
  // is valid until the map is next modified.
  T* Find(const Instruction* inst) {
    if (inst != nullptr) {
      const uint32_t unique_id = inst->unique_id_or_zero();
      if (unique_id < slots_.size() && slots_[unique_id].inst == inst) {
        return &slots_[unique_id].value;
      }
    }
    if (!aliases_.empty()) {
      auto iter = aliases_.find(inst);
      if (iter != aliases_.end()) return &iter->second;
    }
    return nullptr;
  }

  // Returns the value mapped to |inst|, value-initializing it first if there
  // was none.
  T& operator[](const Instruction* inst) {
    if (T* value = Find(inst)) return *value;
    if (inst == nullptr) return aliases_[inst];
    const uint32_t unique_id = inst->unique_id_or_zero();
    if (unique_id >= slots_.size()) {
      slots_.resize(std::max<size_t>(unique_id + 1, slots_.size() * 2));
    }
    Slot& slot = slots_[unique_id];
    if (slot.inst != nullptr) return aliases_[inst];
    slot.inst = inst;
    slot.value = T();
    return slot.value;
  }

  // Removes the value mapped to |inst|, if any.
  void Erase(const Instruction* inst) {
    if (inst != nullptr) {
      const uint32_t unique_id = inst->unique_id_or_zero();
      if (unique_id < slots_.size() && slots_[unique_id].inst == inst) {
        slots_[unique_id].inst = nullptr;
        slots_[unique_id].value = T();
        return;
      }
    }
    if (!aliases_.empty()) aliases_.erase(inst);
  }

  void Clear() {
    slots_.clear();
    aliases_.clear();
  }

 private:
  struct Slot {
    const Instruction* inst = nullptr;
    T value = T();
  };

  // Indexed by unique id.
  std::vector<Slot> slots_;
  std::unordered_map<const Instruction*, T> aliases_;
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_INSTRUCTION_MAP_H_

// Copyright (c) 2026 The Khronos Group Inc.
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

#include "source/opt/register_pressure_scheduling_pass.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace spvtools {
namespace opt {
namespace {

// Segments larger than this are left alone to bound the run time.
constexpr size_t kMaxSegmentSize = 4096;

// The maximum number of times the instructions of a segment are revisited.
constexpr uint32_t kMaxRounds = 2;

// Aggregate types are capped at this many registers, beyond which they would
// not be held in registers anyway.
constexpr uint64_t kMaxAggregateWidth = 64;

// A position past the end of a segment, used for values that stay live after
// the segment.
constexpr int kLiveAfterSegment = std::numeric_limits<int>::max();

// Calls |f| with each id used by |inst|, other than its result type.
template <typename F>
void ForEachUsedId(const Instruction* inst, F&& f) {
  for (uint32_t i = 0; i < inst->NumOperands(); ++i) {
    const Operand& operand = inst->GetOperand(i);
    if (spvIsInIdType(operand.type)) f(operand.words[0]);
  }
}

// A fixed-size bit set over the values of a function.
class ValueSet {
 public:
  explicit ValueSet(size_t size) : words_((size + 63) / 64, 0) {}
  bool Get(uint32_t i) const { return (words_[i / 64] >> (i % 64)) & 1; }
  void Set(uint32_t i) { words_[i / 64] |= uint64_t(1) << (i % 64); }
  void Clear(uint32_t i) { words_[i / 64] &= ~(uint64_t(1) << (i % 64)); }
  bool operator!=(const ValueSet& other) const {
    return words_ != other.words_;
  }
  void Union(const ValueSet& other) {
    for (size_t i = 0; i < words_.size(); ++i) words_[i] |= other.words_[i];
  }
  // Sets this to |gen| | (this & ~|kill|).
  void Transfer(const ValueSet& gen, const ValueSet& kill) {
    for (size_t i = 0; i < words_.size(); ++i) {
      words_[i] = gen.words_[i] | (words_[i] & ~kill.words_[i]);
    }
  }
  // Calls |f| with each element of the set.
  template <typename F>
  void ForEach(F&& f) const {
    for (size_t i = 0; i < words_.size(); ++i) {
      uint32_t bit = 0;
      for (uint64_t word = words_[i]; word != 0; word >>= 1, ++bit) {
        if (word & 1) f(uint32_t(i * 64 + bit));
      }
    }
  }

 private:
  std::vector<uint64_t> words_;
};

// A range of indices stored in a pool shared by the nodes of a segment.
struct IndexRange {
  const uint32_t* first = nullptr;
  const uint32_t* last = nullptr;
  const uint32_t* begin() const { return first; }
  const uint32_t* end() const { return last; }
  bool empty() const { return first == last; }
};

// An instruction of a segment.
struct Node {
  Instruction* inst = nullptr;
  // The segment value defined by the instruction, or -1.
  int result = -1;
  // The segment values with a nonzero width used by the instruction.
  IndexRange operands;
  // The nodes defining an operand of the instruction.
  IndexRange deps;
  // The nodes using the result of the instruction.
  IndexRange users;
  bool movable = false;
};

// A value used or defined in a segment.
struct Value {
  uint32_t width = 0;
  // True if the value is used after the segment.
  bool live_after = false;
  // The position of the defining node, or -1 if defined before the segment.
  int def_pos = -1;
  // The nodes using the value.
  IndexRange users;
  // The largest and second largest positions of a node using the value, or -1.
  int last_use = -1;
  int prev_use = -1;
};

// Storage for the index ranges of the nodes and values of a segment.
struct SegmentPools {
  std::vector<uint32_t> operands;
  std::vector<uint32_t> deps;
  std::vector<uint32_t> users;
  std::vector<uint32_t> value_users;
  std::vector<uint32_t> operand_begin;
  std::vector<uint32_t> dep_begin;
  std::vector<uint32_t> user_begin;
  std::vector<uint32_t> value_user_begin;
};

// Returns true if |value| is in [|first|, |last|).
bool Contains(const std::vector<uint32_t>& pool, size_t first, uint32_t value) {
  return std::find(pool.begin() + first, pool.end(), value) != pool.end();
}

// Fills |pool| with, for each target in [0, |count|), the sources referring to
// it, given that |refs[begin[s]..begin[s+1])| are the targets referred to by
// source |s|.  |offsets[t]| is set to the start of the sources of target |t|.
void Invert(const std::vector<uint32_t>& refs,
            const std::vector<uint32_t>& begin, size_t count,
            std::vector<uint32_t>* offsets, std::vector<uint32_t>* pool) {
  offsets->assign(count + 1, 0);
  for (uint32_t target : refs) ++(*offsets)[target + 1];
  for (size_t t = 0; t < count; ++t) (*offsets)[t + 1] += (*offsets)[t];
  pool->resize(refs.size());
  std::vector<uint32_t> next(offsets->begin(), offsets->end() - 1);
  for (size_t source = 0; source + 1 < begin.size(); ++source) {
    for (uint32_t r = begin[source]; r < begin[source + 1]; ++r) {
      (*pool)[next[refs[r]]++] = uint32_t(source);
    }
  }
}

// Schedules the instructions of a segment, a range of instructions of a block
// that contains no instruction that other instructions cannot be moved across.
class SegmentScheduler {
 public:
  SegmentScheduler(std::vector<Node>* nodes, std::vector<Value>* values,
                   uint32_t max_pressure)
      : nodes_(*nodes), values_(*values), max_pressure_(max_pressure) {}

  // Reorders the nodes.  Returns true if the order changed.
  bool Run();

  const std::vector<uint32_t>& order() const { return order_; }

 private:
  struct Move {
    int64_t delta = 0;
    int target = -1;
  };

  // Sets |pos_|, |order_|, the use positions of values and the pressure.
  void Initialize();

  // Recomputes the use positions of |value|.
  void ComputeUsePositions(Value* value);

  // Returns the last position at which |operand| is used other than by the
  // node at |pos|, |kLiveAfterSegment| if it stays live after the segment, or
  // -1.
  int OtherLastUse(int operand, int pos) const {
    const Value& value = values_[operand];
    if (value.live_after) return kLiveAfterSegment;
    return value.last_use == pos ? value.prev_use : value.last_use;
  }

  // Returns true if the result of |node| is used.
  bool ResultIsLive(const Node& node) const {
    if (node.result < 0) return !node.users.empty();
    const Value& result = values_[node.result];
    return result.live_after || !result.users.empty();
  }

  // Sets |operand_uses_| to the last position at which each operand of |k|
  // that is not live after the segment is used other than by |k|, and its
  // width.
  void CollectOperandUses(uint32_t k) const;

  // Returns the best move of |k| to a later or an earlier position that lowers
  // the total pressure without raising the pressure anywhere above the
  // maximum, or a move with a negative target if there is none.
  Move EvaluateSink(uint32_t k) const;
  Move EvaluateHoist(uint32_t k) const;
  void ApplySink(uint32_t k, int target);
  void ApplyHoist(uint32_t k, int target);

  // Updates the use and definition positions of the values used or defined by
  // the nodes now at positions [first, last] after they shifted by |shift|.
  void ShiftPositions(int first, int last, int shift, uint32_t moved_node);

  std::vector<Node>& nodes_;
  std::vector<Value>& values_;
  const uint32_t max_pressure_;

  // order_[i] is the node at position i, and pos_[n] the position of node n.
  std::vector<uint32_t> order_;
  std::vector<int> pos_;
  // live_weight_[i] is the number of registers live after position i, and
  // pressure_[i] the pressure at position i.
  std::vector<int64_t> live_weight_;
  std::vector<int64_t> pressure_;
  // The number of registers live before the first position.
  int64_t live_weight_in_ = 0;
  // Scratch storage to visit each value once per move.
  std::vector<uint32_t> value_stamp_;
  uint32_t stamp_ = 0;
  // Scratch storage for the other last uses of the operands of a node.
  mutable std::vector<std::pair<int, uint32_t>> operand_uses_;
};

void SegmentScheduler::ComputeUsePositions(Value* value) {
  value->last_use = -1;
  value->prev_use = -1;
  for (uint32_t user : value->users) {
    int p = pos_[user];
    if (p > value->last_use) {
      value->prev_use = value->last_use;
      value->last_use = p;
    } else if (p > value->prev_use) {
      value->prev_use = p;
    }
  }
}

void SegmentScheduler::Initialize() {
  const size_t n = nodes_.size();
  order_.resize(n);
  pos_.resize(n);
  for (uint32_t i = 0; i < n; ++i) {
    order_[i] = i;
    pos_[i] = int(i);
  }
  for (uint32_t i = 0; i < n; ++i) {
    if (nodes_[i].result >= 0) values_[nodes_[i].result].def_pos = int(i);
  }
  for (Value& value : values_) ComputeUsePositions(&value);
  value_stamp_.assign(values_.size(), 0);

  // Backward sweep to compute the registers live after each position.
  live_weight_.assign(n, 0);
  pressure_.assign(n, 0);
  std::vector<char> live(values_.size(), 0);
  int64_t weight = 0;
  for (size_t v = 0; v < values_.size(); ++v) {
    if (values_[v].live_after) {
      live[v] = 1;
      weight += values_[v].width;
    }
  }
  for (size_t p = n; p-- > 0;) {
    const Node& node = nodes_[order_[p]];
    live_weight_[p] = weight;
    pressure_[p] = weight;
    if (node.result >= 0) {
      if (live[node.result]) {
        live[node.result] = 0;
        weight -= values_[node.result].width;
      } else {
        pressure_[p] += values_[node.result].width;
      }
    }
    for (int operand : node.operands) {
      if (!live[operand]) {
        live[operand] = 1;
        weight += values_[operand].width;
      }
    }
  }
  live_weight_in_ = weight;
}

// Moving node |k| from position p to position t > p shifts the nodes at
// positions p+1..t up by one.  At each of these nodes the result of |k| is no
// longer live, and the operands of |k| whose other uses are all before the node
// become live.  The pressure at |k| becomes the registers live after the node
// that was at t, because the same values are used after both.
SegmentScheduler::Move SegmentScheduler::EvaluateSink(uint32_t k) const {
  Move best;
  const Node& node = nodes_[k];
  const int p = pos_[k];
  const int64_t result_width =
      node.result >= 0 ? values_[node.result].width : 0;

  // The node must stay before its first user.
  int last_target = int(nodes_.size()) - 1;
  for (uint32_t user : node.users) {
    last_target = std::min(last_target, pos_[user] - 1);
  }
  if (last_target <= p) return best;

  CollectOperandUses(k);
  // The change of pressure at the node that was at position j.
  auto change_at = [&](int j) {
    int64_t d = -result_width;
    for (const auto& use : operand_uses_) {
      if (use.first <= j) d += use.second;
    }
    return d;
  };
  auto evaluate = [&](int t) {
    if (t <= p || t > last_target) return;
    const int64_t new_pressure = live_weight_[t];
    if (new_pressure > int64_t(max_pressure_)) return;
    int64_t delta = -int64_t(t - p) * result_width;
    for (const auto& use : operand_uses_) {
      const int first = std::max(p + 1, use.first);
      if (first <= t) delta += int64_t(t - first + 1) * use.second;
    }
    delta += new_pressure - pressure_[p];
    if (delta > 0 || (best.target >= 0 && delta >= best.delta)) return;
    // The pressure at the moved-over nodes must stay within the maximum.
    if (change_at(t) > 0) {
      for (int j = p + 1; j <= t; ++j) {
        if (pressure_[j] + change_at(j) > int64_t(max_pressure_)) return;
      }
    }
    best.delta = delta;
    best.target = t;
  };
  // The total change of pressure is linear between the positions at which an
  // operand becomes live, so only those need to be considered.
  evaluate(last_target);
  for (const auto& use : operand_uses_) evaluate(use.first - 1);
  return best;
}

// Moving node |k| from position p to position t < p shifts the nodes at
// positions t..p-1 down by one.  At each of these nodes the result of |k|
// becomes live, and the operands of |k| whose other uses are all before the
// node are no longer live.
SegmentScheduler::Move SegmentScheduler::EvaluateHoist(uint32_t k) const {
  Move best;
  const Node& node = nodes_[k];
  const int p = pos_[k];
  const int64_t result_width =
      node.result >= 0 ? values_[node.result].width : 0;

  // The node must stay after the definitions of its operands.
  int first_target = 0;
  for (uint32_t dep : node.deps) {
    first_target = std::max(first_target, pos_[dep] + 1);
  }
  if (first_target >= p) return best;

  CollectOperandUses(k);
  // The change of pressure at the node that was at position j.
  auto change_at = [&](int j) {
    int64_t d = result_width;
    for (const auto& use : operand_uses_) {
      if (use.first <= j) d -= use.second;
    }
    return d;
  };
  auto evaluate = [&](int t) {
    if (t < first_target || t >= p) return;
    int64_t new_pressure =
        (t == 0 ? live_weight_in_ : live_weight_[t - 1]) + result_width;
    int64_t delta = int64_t(p - t) * result_width;
    for (const auto& use : operand_uses_) {
      const int first = std::max(t, use.first);
      if (first < p) delta -= int64_t(p - first) * use.second;
      if (use.first < t) new_pressure -= use.second;
    }
    if (new_pressure > int64_t(max_pressure_)) return;
    delta += new_pressure - pressure_[p];
    if (delta >= 0 || (best.target >= 0 && delta >= best.delta)) return;
    // The pressure at the moved-over nodes must stay within the maximum.
    if (change_at(t) > 0) {
      for (int j = t; j < p; ++j) {
        if (pressure_[j] + change_at(j) > int64_t(max_pressure_)) return;
      }
    }
    best.delta = delta;
    best.target = t;
  };
  // The total change of pressure is linear between the positions at which an
  // operand dies, so only those need to be considered.
  evaluate(first_target);
  for (const auto& use : operand_uses_) evaluate(use.first);
  return best;
}

void SegmentScheduler::CollectOperandUses(uint32_t k) const {
  const Node& node = nodes_[k];
  const int p = pos_[k];
  operand_uses_.clear();
  for (int operand : node.operands) {
    const int use = OtherLastUse(operand, p);
    if (use != kLiveAfterSegment) {
      operand_uses_.emplace_back(use, values_[operand].width);
    }
  }
}

void SegmentScheduler::ShiftPositions(int first, int last, int shift,
                                      uint32_t moved_node) {
  ++stamp_;
  for (int q = first; q <= last; ++q) {
    const Node& node = nodes_[order_[q]];
    if (node.result >= 0) values_[node.result].def_pos += shift;
    for (int operand : node.operands) {
      if (value_stamp_[operand] == stamp_) continue;
      value_stamp_[operand] = stamp_;
      Value& value = values_[operand];
      // Positions in the shifted range moved by |shift|; positions outside of
      // it did not move.
      const int old_first = first - shift;
      const int old_last = last - shift;
      if (value.last_use >= old_first && value.last_use <= old_last) {
        value.last_use += shift;
      }
      if (value.prev_use >= old_first && value.prev_use <= old_last) {
        value.prev_use += shift;
      }
    }
  }
  const Node& moved = nodes_[moved_node];
  if (moved.result >= 0) values_[moved.result].def_pos = pos_[moved_node];
  for (int operand : moved.operands) ComputeUsePositions(&values_[operand]);
}

void SegmentScheduler::ApplySink(uint32_t k, int target) {
  const Node& node = nodes_[k];
  const int p = pos_[k];
  const int64_t result_width =
      node.result >= 0 ? values_[node.result].width : 0;
  // Compute the pressure changes before positions are updated.
  CollectOperandUses(k);
  for (int j = p + 1; j <= target; ++j) {
    int64_t d = -result_width;
    for (const auto& use : operand_uses_) {
      if (use.first <= j) d += use.second;
    }
    live_weight_[j - 1] = live_weight_[j] + d;
    pressure_[j - 1] = pressure_[j] + d;
    order_[j - 1] = order_[j];
    pos_[order_[j - 1]] = j - 1;
  }
  // The registers live after |k| are the ones that were live after |target|.
  pressure_[target] = live_weight_[target];
  order_[target] = k;
  pos_[k] = target;
  ShiftPositions(p, target - 1, -1, k);
}

void SegmentScheduler::ApplyHoist(uint32_t k, int target) {
  const Node& node = nodes_[k];
  const int p = pos_[k];
  const int64_t result_width =
      node.result >= 0 ? values_[node.result].width : 0;
  CollectOperandUses(k);
  int64_t new_weight =
      (target == 0 ? live_weight_in_ : live_weight_[target - 1]) + result_width;
  for (const auto& use : operand_uses_) {
    if (use.first < target) new_weight -= use.second;
  }
  for (int j = p - 1; j >= target; --j) {
    int64_t d = result_width;
    for (const auto& use : operand_uses_) {
      if (use.first <= j) d -= use.second;
    }
    live_weight_[j + 1] = live_weight_[j] + d;
    pressure_[j + 1] = pressure_[j] + d;
    order_[j + 1] = order_[j];
    pos_[order_[j + 1]] = j + 1;
  }
  live_weight_[target] = new_weight;
  pressure_[target] = new_weight;
  order_[target] = k;
  pos_[k] = target;
  ShiftPositions(target + 1, p, 1, k);
}

bool SegmentScheduler::Run() {
  Initialize();
  const uint32_t n = uint32_t(nodes_.size());
  bool changed = false;
  for (uint32_t round = 0; round < kMaxRounds; ++round) {
    bool round_changed = false;
    for (uint32_t i = 0; i < n; ++i) {
      // Alternate the direction in which the nodes are visited.
      const uint32_t k = (round % 2 == 0) ? n - 1 - i : i;
      const Node& node = nodes_[k];
      if (!node.movable || !ResultIsLive(node)) continue;
      Move sink = EvaluateSink(k);
      Move hoist = EvaluateHoist(k);
      if (sink.target >= 0 && (hoist.target < 0 || sink.delta <= hoist.delta)) {
        ApplySink(k, sink.target);
        round_changed = true;
      } else if (hoist.target >= 0) {
        ApplyHoist(k, hoist.target);
        round_changed = true;
      }
    }
    if (!round_changed) break;
    changed = true;
  }

  // Instructions that define opaque handles or pointers, such as access chains
  // and image loads, do not use registers in this model.  Place them right
  // before their first user, unless that keeps one of their operands alive
  // longer.
  for (int q = int(n) - 1; q >= 0; --q) {
    const uint32_t k = order_[q];
    const Node& node = nodes_[k];
    if (!node.movable || node.users.empty() ||
        (node.result >= 0 && values_[node.result].width != 0)) {
      continue;
    }
    int target = int(n) - 1;
    for (uint32_t user : node.users) target = std::min(target, pos_[user] - 1);
    for (int operand : node.operands) {
      int use = OtherLastUse(operand, q);
      if (use != kLiveAfterSegment) target = std::min(target, use);
    }
    if (target <= q) continue;
    for (int j = q + 1; j <= target; ++j) {
      order_[j - 1] = order_[j];
      pos_[order_[j - 1]] = j - 1;
    }
    order_[target] = k;
    pos_[k] = target;
    // The pressure bookkeeping is not needed anymore, only the use positions.
    ++stamp_;
    for (int j = q; j < target; ++j) {
      for (int operand : nodes_[order_[j]].operands) {
        if (value_stamp_[operand] == stamp_) continue;
        value_stamp_[operand] = stamp_;
        ComputeUsePositions(&values_[operand]);
      }
    }
    for (int operand : node.operands) ComputeUsePositions(&values_[operand]);
    changed = true;
  }
  return changed;
}

}  // namespace

uint32_t RegisterPressureSchedulingPass::TypeWidth(uint32_t type_id) {
  auto it = type_width_.find(type_id);
  if (it != type_width_.end()) return it->second;

  uint64_t width = 1;
  const Instruction* type = get_def_use_mgr()->GetDef(type_id);
  if (type != nullptr) {
    switch (type->opcode()) {
      case spv::Op::OpTypeBool:
        width = 1;
        break;
      case spv::Op::OpTypeInt:
      case spv::Op::OpTypeFloat:
        width = type->GetSingleWordInOperand(0) > 32 ? 2 : 1;
        break;
      case spv::Op::OpTypeVector:
      case spv::Op::OpTypeMatrix:
        width = uint64_t(TypeWidth(type->GetSingleWordInOperand(0))) *
                type->GetSingleWordInOperand(1);
        break;
      case spv::Op::OpTypeArray: {
        uint64_t length = 1;
        const Instruction* length_inst =
            get_def_use_mgr()->GetDef(type->GetSingleWordInOperand(1));
        if (length_inst != nullptr &&
            length_inst->opcode() == spv::Op::OpConstant) {
          length = length_inst->GetSingleWordInOperand(0);
        }
        width = std::min(
            uint64_t(TypeWidth(type->GetSingleWordInOperand(0))) * length,
            kMaxAggregateWidth);
        break;
      }
      case spv::Op::OpTypeStruct: {
        uint64_t sum = 0;
        for (uint32_t i = 0; i < type->NumInOperands(); ++i) {
          sum += TypeWidth(type->GetSingleWordInOperand(i));
        }
        width = std::min(std::max<uint64_t>(sum, 1), kMaxAggregateWidth);
        break;
      }
      case spv::Op::OpTypeVoid:
      case spv::Op::OpTypeFunction:
      case spv::Op::OpTypePointer:
      case spv::Op::OpTypeUntypedPointerKHR:
      case spv::Op::OpTypeImage:
      case spv::Op::OpTypeSampler:
      case spv::Op::OpTypeSampledImage:
        width = 0;
        break;
      default:
        width = 1;
        break;
    }
  }
  const uint32_t result = uint32_t(std::min(width, uint64_t(1) << 31));
  type_width_[type_id] = result;
  return result;
}

uint32_t RegisterPressureSchedulingPass::ResultWidth(const Instruction* inst) {
  if (!inst->HasResultId() || !inst->HasResultType()) return 0;
  if (inst->opcode() == spv::Op::OpVariable) {
    // A variable that is not promoted to registers holds its contents.
    const Instruction* pointer_type =
        get_def_use_mgr()->GetDef(inst->type_id());
    if (pointer_type == nullptr ||
        pointer_type->opcode() != spv::Op::OpTypePointer) {
      return 0;
    }
    return TypeWidth(pointer_type->GetSingleWordInOperand(1));
  }
  return TypeWidth(inst->type_id());
}

bool RegisterPressureSchedulingPass::IsMovable(Instruction* inst) {
  if (!context()->IsCombinatorInstruction(inst)) return false;
  switch (inst->opcode()) {
    case spv::Op::OpPhi:
    case spv::Op::OpVariable:
    case spv::Op::OpImageRead:
    case spv::Op::OpImageSparseRead:
      return false;
    case spv::Op::OpLoad:
      break;
    default:
      return inst->HasResultId();
  }

  const uint32_t kMemoryAccessInIdx = 1;
  if (inst->NumInOperands() > kMemoryAccessInIdx &&
      (inst->GetSingleWordInOperand(kMemoryAccessInIdx) &
       uint32_t(spv::MemoryAccessMask::Volatile))) {
    return false;
  }
  const Instruction* base = inst->GetBaseAddress();
  if (base == nullptr) return false;
  auto cached = movable_load_base_.find(base->result_id());
  if (cached != movable_load_base_.end()) return cached->second;

  // Loads can only be moved if nothing can write the memory they read.
  bool movable = inst->IsReadOnlyLoad();
  if (movable) {
    analysis::DecorationManager* decoration_mgr = get_decoration_mgr();
    if (decoration_mgr->HasDecoration(base->result_id(),
                                      spv::Decoration::Volatile)) {
      movable = false;
    }
    // The helper invocation built-in can change during the execution of the
    // invocation.
    decoration_mgr->ForEachDecoration(
        base->result_id(), uint32_t(spv::Decoration::BuiltIn),
        [&movable](const Instruction& decoration) {
          const uint32_t kBuiltInInIdx = 2;
          if (spv::BuiltIn(decoration.GetSingleWordInOperand(kBuiltInInIdx)) ==
              spv::BuiltIn::HelperInvocation) {
            movable = false;
          }
        });
  }
  movable_load_base_[base->result_id()] = movable;
  return movable;
}

bool RegisterPressureSchedulingPass::CanMoveAcross(
    const Instruction* inst) const {
  // Side-effect free instructions and loads of read-only memory can be moved
  // across these: they cannot stop the invocation or change the values the
  // movable instructions compute.  Any other instruction splits the block.
  // Image writes are not included, since the image may also be bound as a
  // sampled image.
  switch (inst->opcode()) {
    case spv::Op::OpLoad:
    case spv::Op::OpStore:
    case spv::Op::OpCopyMemory:
    case spv::Op::OpCopyMemorySized:
    case spv::Op::OpImageRead:
    case spv::Op::OpImageSparseRead:
    case spv::Op::OpVariable:
    case spv::Op::OpAtomicLoad:
    case spv::Op::OpAtomicStore:
    case spv::Op::OpAtomicExchange:
    case spv::Op::OpAtomicCompareExchange:
    case spv::Op::OpAtomicIIncrement:
    case spv::Op::OpAtomicIDecrement:
    case spv::Op::OpAtomicIAdd:
    case spv::Op::OpAtomicISub:
    case spv::Op::OpAtomicSMin:
    case spv::Op::OpAtomicUMin:
    case spv::Op::OpAtomicSMax:
    case spv::Op::OpAtomicUMax:
    case spv::Op::OpAtomicAnd:
    case spv::Op::OpAtomicOr:
    case spv::Op::OpAtomicXor:
    case spv::Op::OpAtomicFAddEXT:
    case spv::Op::OpAtomicFMinEXT:
    case spv::Op::OpAtomicFMaxEXT:
      return true;
    default:
      return false;
  }
}

Pass::Status RegisterPressureSchedulingPass::Process() {
  movable_load_base_.clear();
  bool modified = false;
  for (Function& func : *get_module()) {
    modified |= ProcessFunction(&func);
  }
  return modified ? Status::SuccessWithChange : Status::SuccessWithoutChange;
}

bool RegisterPressureSchedulingPass::ProcessFunction(Function* func) {
  if (func->IsDeclaration()) return false;

  // Number the values defined in the function that use registers.
  const uint32_t id_bound = get_module()->IdBound();
  std::vector<int> value_of_id(id_bound, -1);
  std::vector<uint32_t> value_width;
  auto add_value = [&](const Instruction* inst) {
    const uint32_t width = ResultWidth(inst);
    if (width == 0 || inst->result_id() >= id_bound) return;
    value_of_id[inst->result_id()] = int(value_width.size());
    value_width.push_back(width);
  };
  func->ForEachParam(
      [&add_value](const Instruction* param) { add_value(param); });
  for (BasicBlock& block : *func) {
    for (Instruction& inst : block) add_value(&inst);
  }
  const uint32_t num_values = uint32_t(value_width.size());
  if (num_values == 0) return false;
  auto value_of = [&value_of_id, id_bound](uint32_t id) {
    return id < id_bound ? value_of_id[id] : -1;
  };

  // Compute which values are live at the end of each block.  A value used by
  // an OpPhi is live at the end of the corresponding predecessor.
  std::vector<BasicBlock*> blocks;
  std::vector<int> block_of_id(id_bound, -1);
  for (BasicBlock& block : *func) {
    if (block.id() < id_bound) block_of_id[block.id()] = int(blocks.size());
    blocks.push_back(&block);
  }
  auto block_of = [&block_of_id, id_bound](uint32_t id) {
    return id < id_bound ? block_of_id[id] : -1;
  };
  const uint32_t num_blocks = uint32_t(blocks.size());
  std::vector<ValueSet> gen(num_blocks, ValueSet(num_values));
  std::vector<ValueSet> kill(num_blocks, ValueSet(num_values));
  std::vector<ValueSet> phi_uses(num_blocks, ValueSet(num_values));
  std::vector<std::vector<uint32_t>> successors(num_blocks);
  for (uint32_t b = 0; b < num_blocks; ++b) {
    for (const Instruction& inst : *blocks[b]) {
      if (inst.opcode() == spv::Op::OpPhi) {
        for (uint32_t i = 0; i + 1 < inst.NumInOperands(); i += 2) {
          const int value = value_of(inst.GetSingleWordInOperand(i));
          const int pred = block_of(inst.GetSingleWordInOperand(i + 1));
          if (value >= 0 && pred >= 0) phi_uses[pred].Set(uint32_t(value));
        }
      } else {
        ForEachUsedId(&inst, [&](uint32_t id) {
          const int value = value_of(id);
          if (value >= 0 && !kill[b].Get(uint32_t(value))) {
            gen[b].Set(uint32_t(value));
          }
        });
      }
      if (inst.HasResultId()) {
        const int value = value_of(inst.result_id());
        if (value >= 0) kill[b].Set(uint32_t(value));
      }
    }
    blocks[b]->ForEachSuccessorLabel([&](uint32_t label) {
      const int succ = block_of(label);
      if (succ >= 0) successors[b].push_back(uint32_t(succ));
    });
  }
  std::vector<ValueSet> live_in(num_blocks, ValueSet(num_values));
  std::vector<ValueSet> live_out(num_blocks, ValueSet(num_values));
  for (bool changed = true; changed;) {
    changed = false;
    for (uint32_t b = num_blocks; b-- > 0;) {
      ValueSet out = phi_uses[b];
      for (uint32_t succ : successors[b]) out.Union(live_in[succ]);
      ValueSet in = out;
      in.Transfer(gen[b], kill[b]);
      if (out != live_out[b] || in != live_in[b]) {
        live_out[b] = std::move(out);
        live_in[b] = std::move(in);
        changed = true;
      }
    }
  }

  // Find the maximum pressure in the function.  Moves never raise it.
  uint32_t max_pressure = 0;
  std::vector<char> live(num_values, 0);
  std::vector<uint32_t> live_list;
  for (uint32_t b = 0; b < num_blocks; ++b) {
    uint64_t weight = 0;
    live_out[b].ForEach([&](uint32_t v) {
      live[v] = 1;
      live_list.push_back(v);
      weight += value_width[v];
    });
    for (auto it = blocks[b]->rbegin(); it != blocks[b]->rend(); ++it) {
      const Instruction& inst = *it;
      const int result = inst.HasResultId() ? value_of(inst.result_id()) : -1;
      if (inst.opcode() != spv::Op::OpPhi) {
        uint64_t pressure = weight;
        if (result >= 0 && !live[result]) pressure += value_width[result];
        max_pressure = std::max<uint32_t>(
            max_pressure, uint32_t(std::min<uint64_t>(pressure, UINT32_MAX)));
      }
      if (result >= 0 && live[result]) {
        live[result] = 0;
        weight -= value_width[result];
      }
      if (inst.opcode() != spv::Op::OpPhi) {
        ForEachUsedId(&inst, [&](uint32_t id) {
          const int value = value_of(id);
          if (value >= 0 && !live[value]) {
            live[value] = 1;
            live_list.push_back(uint32_t(value));
            weight += value_width[value];
          }
        });
      }
    }
    for (uint32_t v : live_list) live[v] = 0;
    live_list.clear();
  }

  bool modified = false;
  std::vector<int> segment_value(num_values, -1);
  std::vector<int> last_use(num_values, -1);
  std::vector<uint32_t> used_list;
  std::vector<int> node_of_id(id_bound, -1);
  std::vector<Instruction*> insts;
  std::vector<char> movable;
  std::vector<Instruction*> new_insts;
  SegmentPools pools;
  for (uint32_t b = 0; b < num_blocks; ++b) {
    BasicBlock* block = blocks[b];
    // The instructions that can be reordered: all but the OpPhi and OpVariable
    // instructions at the start, and the merge and branch instructions.
    insts.clear();
    movable.clear();
    Instruction* merge = block->GetMergeInst();
    Instruction* terminator = block->terminator();
    bool any_movable = false;
    for (Instruction& inst : *block) {
      if (inst.opcode() == spv::Op::OpPhi ||
          inst.opcode() == spv::Op::OpVariable || &inst == merge ||
          &inst == terminator) {
        continue;
      }
      insts.push_back(&inst);
      movable.push_back(IsMovable(&inst));
      any_movable |= bool(movable.back());
    }
    if (insts.size() < 3 || !any_movable) continue;

    // The last position at which each value is used, where uses in the merge
    // and branch instructions or in later blocks count as uses after the end.
    const int end_pos = int(insts.size());
    auto note_use = [&](uint32_t id, int pos) {
      const int value = value_of(id);
      if (value < 0) return;
      if (last_use[value] < 0) used_list.push_back(uint32_t(value));
      last_use[value] = pos;
    };
    for (int i = 0; i < end_pos; ++i) {
      ForEachUsedId(insts[i], [&](uint32_t id) { note_use(id, i); });
    }
    if (merge != nullptr) {
      ForEachUsedId(merge, [&](uint32_t id) { note_use(id, end_pos); });
    }
    ForEachUsedId(terminator, [&](uint32_t id) { note_use(id, end_pos); });
    live_out[b].ForEach([&](uint32_t v) {
      if (last_use[v] < 0) used_list.push_back(v);
      last_use[v] = end_pos;
    });

    // Split |insts| into segments that instructions cannot be moved out of.
    new_insts.clear();
    bool block_changed = false;
    size_t start = 0;
    while (start < insts.size()) {
      size_t end = start;
      bool has_barrier = false;
      while (end < insts.size()) {
        if (!movable[end] && !CanMoveAcross(insts[end])) {
          has_barrier = true;
          break;
        }
        ++end;
      }

      const size_t size = end - start;
      bool scheduled = false;
      bool segment_has_movable = false;
      for (size_t i = start; i < end; ++i) segment_has_movable |= movable[i];
      if (size >= 3 && size <= kMaxSegmentSize && segment_has_movable) {
        std::vector<Node> nodes(size);
        std::vector<Value> values;
        std::vector<uint32_t> segment_values;
        pools.operands.clear();
        pools.deps.clear();
        pools.operand_begin.clear();
        pools.dep_begin.clear();
        auto segment_value_of = [&](uint32_t value) {
          if (segment_value[value] < 0) {
            segment_value[value] = int(values.size());
            values.emplace_back();
            values.back().width = value_width[value];
            values.back().live_after = last_use[value] >= int(end);
            segment_values.push_back(value);
          }
          return segment_value[value];
        };
        for (uint32_t i = 0; i < size; ++i) {
          Instruction* inst = insts[start + i];
          Node& node = nodes[i];
          node.inst = inst;
          node.movable = movable[start + i];
          const size_t operand_begin = pools.operands.size();
          const size_t dep_begin = pools.deps.size();
          pools.operand_begin.push_back(uint32_t(operand_begin));
          pools.dep_begin.push_back(uint32_t(dep_begin));
          ForEachUsedId(inst, [&](uint32_t id) {
            const int producer = id < id_bound ? node_of_id[id] : -1;
            if (producer >= 0 &&
                !Contains(pools.deps, dep_begin, uint32_t(producer))) {
              pools.deps.push_back(uint32_t(producer));
            }
            const int value = value_of(id);
            if (value >= 0) {
              const uint32_t sv = uint32_t(segment_value_of(uint32_t(value)));
              if (!Contains(pools.operands, operand_begin, sv)) {
                pools.operands.push_back(sv);
              }
            }
          });
          if (inst->HasResultId() && inst->result_id() < id_bound) {
            node_of_id[inst->result_id()] = int(i);
            const int value = value_of(inst->result_id());
            if (value >= 0) node.result = segment_value_of(uint32_t(value));
          }
        }
        pools.operand_begin.push_back(uint32_t(pools.operands.size()));
        pools.dep_begin.push_back(uint32_t(pools.deps.size()));
        Invert(pools.deps, pools.dep_begin, size, &pools.user_begin,
               &pools.users);
        Invert(pools.operands, pools.operand_begin, values.size(),
               &pools.value_user_begin, &pools.value_users);
        for (uint32_t i = 0; i < size; ++i) {
          nodes[i].operands = {
              pools.operands.data() + pools.operand_begin[i],
              pools.operands.data() + pools.operand_begin[i + 1]};
          nodes[i].deps = {pools.deps.data() + pools.dep_begin[i],
                           pools.deps.data() + pools.dep_begin[i + 1]};
          nodes[i].users = {pools.users.data() + pools.user_begin[i],
                            pools.users.data() + pools.user_begin[i + 1]};
        }
        for (size_t v = 0; v < values.size(); ++v) {
          values[v].users = {
              pools.value_users.data() + pools.value_user_begin[v],
              pools.value_users.data() + pools.value_user_begin[v + 1]};
        }

        SegmentScheduler scheduler(&nodes, &values, max_pressure);
        if (scheduler.Run()) {
          for (uint32_t k : scheduler.order()) {
            new_insts.push_back(nodes[k].inst);
          }
          scheduled = true;
          block_changed = true;
        }
        for (uint32_t value : segment_values) segment_value[value] = -1;
        for (const Node& node : nodes) {
          if (node.inst->HasResultId() && node.inst->result_id() < id_bound) {
            node_of_id[node.inst->result_id()] = -1;
          }
        }
      }
      if (!scheduled) {
        new_insts.insert(new_insts.end(), insts.begin() + start,
                         insts.begin() + end);
      }
      if (has_barrier) {
        new_insts.push_back(insts[end]);
        ++end;
      }
      start = end;
    }
    for (uint32_t value : used_list) last_use[value] = -1;
    used_list.clear();

    if (block_changed) {
      Instruction* anchor = merge != nullptr ? merge : terminator;
      for (Instruction* inst : new_insts) {
        inst->RemoveFromList();
        inst->InsertBefore(anchor);
      }
      modified = true;
    }
  }
  return modified;
}

}  // namespace opt
}  // namespace spvtools

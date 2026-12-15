// Copyright (c) 2016 Google Inc.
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

#include "source/opt/def_use_manager.h"

#include <algorithm>

namespace spvtools {
namespace opt {
namespace analysis {

DefUseManager::IdInfo* DefUseManager::GetOrCreateIdInfo(uint32_t id) {
  const size_t page = id >> kPageBits;
  if (page >= id_info_pages_.size()) id_info_pages_.resize(page + 1);
  if (!id_info_pages_[page]) id_info_pages_[page].reset(new IdInfo[kPageSize]);
  return &id_info_pages_[page][id & (kPageSize - 1)];
}

size_t DefUseManager::FindNextUserIndex(const Instruction* def,
                                        uint32_t user_unique_id) const {
  const std::vector<Instruction*>* users = UsersOf(def);
  if (users == nullptr) return 0;
  return std::upper_bound(users->begin(), users->end(), user_unique_id,
                          [](uint32_t unique_id, const Instruction* user) {
                            return unique_id < user->unique_id_or_zero();
                          }) -
         users->begin();
}

void DefUseManager::AddUser(uint32_t id, const Instruction* def,
                            Instruction* user) {
  IdInfo* info = GetOrCreateIdInfo(id);
  if (info->users_def_unique_id != def->unique_id_or_zero()) {
    info->users.clear();
    info->users_def_unique_id = def->unique_id_or_zero();
  }
  std::vector<Instruction*>& users = info->users;
  // Instructions are mostly analyzed in the order they were created.
  if (users.empty() || users.back()->unique_id_or_zero() < user->unique_id_or_zero()) {
    users.push_back(user);
    return;
  }
  auto pos = std::lower_bound(users.begin(), users.end(), user->unique_id_or_zero(),
                              [](const Instruction* lhs, uint32_t unique_id) {
                                return lhs->unique_id_or_zero() < unique_id;
                              });
  if (pos != users.end() && (*pos)->unique_id_or_zero() == user->unique_id_or_zero()) return;
  users.insert(pos, user);
}

void DefUseManager::RemoveUser(uint32_t id, const Instruction* def,
                               const Instruction* user) {
  IdInfo* info = FindIdInfo(id);
  if (info == nullptr || info->users_def_unique_id != def->unique_id_or_zero()) return;
  std::vector<Instruction*>& users = info->users;
  auto pos = std::lower_bound(users.begin(), users.end(), user->unique_id_or_zero(),
                              [](const Instruction* lhs, uint32_t unique_id) {
                                return lhs->unique_id_or_zero() < unique_id;
                              });
  if (pos != users.end() && (*pos)->unique_id_or_zero() == user->unique_id_or_zero()) {
    users.erase(pos);
  }
}

const DefUseManager::UseRecord* DefUseManager::FindUseRecord(
    const Instruction* inst) const {
  if (inst == nullptr) return nullptr;
  const uint32_t unique_id = inst->unique_id_or_zero();
  if (unique_id < unique_id_to_use_record_.size()) {
    const uint32_t entry = unique_id_to_use_record_[unique_id];
    if (entry != 0 && use_records_[entry - 1].inst == inst) {
      return &use_records_[entry - 1];
    }
  }
  if (!aliased_use_records_.empty()) {
    auto iter = aliased_use_records_.find(inst);
    if (iter != aliased_use_records_.end()) return &iter->second;
  }
  return nullptr;
}

DefUseManager::UseRecord* DefUseManager::FindUseRecord(
    const Instruction* inst) {
  return const_cast<UseRecord*>(
      static_cast<const DefUseManager*>(this)->FindUseRecord(inst));
}

DefUseManager::UseRecord* DefUseManager::FindOrCreateUseRecord(
    const Instruction* inst) {
  if (UseRecord* record = FindUseRecord(inst)) return record;

  const uint32_t unique_id = inst->unique_id_or_zero();
  if (unique_id >= unique_id_to_use_record_.size()) {
    unique_id_to_use_record_.resize(
        std::max<size_t>(unique_id + 1, unique_id_to_use_record_.size() * 2));
  }
  if (unique_id_to_use_record_[unique_id] != 0) {
    // Another instruction with the same unique id is already recorded.
    UseRecord* record = &aliased_use_records_[inst];
    record->inst = inst;
    return record;
  }

  uint32_t index;
  if (!free_use_records_.empty()) {
    index = free_use_records_.back();
    free_use_records_.pop_back();
  } else {
    index = static_cast<uint32_t>(use_records_.size());
    use_records_.emplace_back();
  }
  unique_id_to_use_record_[unique_id] = index + 1;
  use_records_[index].inst = inst;
  return &use_records_[index];
}

void DefUseManager::RemoveUseRecord(const Instruction* inst) {
  const uint32_t unique_id = inst->unique_id_or_zero();
  if (unique_id < unique_id_to_use_record_.size()) {
    const uint32_t entry = unique_id_to_use_record_[unique_id];
    if (entry != 0 && use_records_[entry - 1].inst == inst) {
      use_records_[entry - 1].inst = nullptr;
      use_records_[entry - 1].used_ids.clear();
      free_use_records_.push_back(entry - 1);
      unique_id_to_use_record_[unique_id] = 0;
      return;
    }
  }
  if (!aliased_use_records_.empty()) aliased_use_records_.erase(inst);
}

void DefUseManager::AnalyzeInstDef(Instruction* inst) {
  const uint32_t def_id = inst->result_id();
  if (def_id != 0) {
    if (Instruction* old_def = GetDef(def_id)) {
      // Clear the original instruction that defining the same result id of the
      // new instruction.
      ClearInst(old_def);
    }
    GetOrCreateIdInfo(def_id)->def = inst;
  } else {
    ClearInst(inst);
  }
}

void DefUseManager::AnalyzeInstUse(Instruction* inst) {
  // Create entry for the given instruction. Note that the instruction may
  // not have any in-operands. In such cases, we still need a entry for those
  // instructions so this manager knows it has seen the instruction later.
  UseRecord* record = FindOrCreateUseRecord(inst);
  if (!record->used_ids.empty()) {
    EraseUseRecordsOfOperandIds(inst);
    record = FindOrCreateUseRecord(inst);
  }
  std::vector<uint32_t>* used_ids = &record->used_ids;
  used_ids->clear();  // It might have existed before.

  for (uint32_t i = 0; i < inst->NumOperands(); ++i) {
    switch (inst->GetOperand(i).type) {
      // For any id type but result id type
      case SPV_OPERAND_TYPE_ID:
      case SPV_OPERAND_TYPE_TYPE_ID:
      case SPV_OPERAND_TYPE_MEMORY_SEMANTICS_ID:
      case SPV_OPERAND_TYPE_SCOPE_ID: {
        uint32_t use_id = inst->GetSingleWordOperand(i);
        Instruction* def = GetDef(use_id);
        assert(def && "Definition is not registered.");
        if (def != nullptr) AddUser(use_id, def, inst);
        used_ids->push_back(use_id);
      } break;
      default:
        break;
    }
  }
}

void DefUseManager::AnalyzeInstDefUse(Instruction* inst) {
  AnalyzeInstDef(inst);
  AnalyzeInstUse(inst);
  // Analyze lines last otherwise they will be cleared when inst is
  // cleared by preceding two calls
  for (auto& l_inst : inst->dbg_line_insts()) AnalyzeInstDefUse(&l_inst);
}

void DefUseManager::UpdateDefUse(Instruction* inst) {
  const uint32_t def_id = inst->result_id();
  if (def_id != 0) {
    if (GetDef(def_id) == nullptr) {
      AnalyzeInstDef(inst);
    }
  }
  AnalyzeInstUse(inst);
}

const DefUseManager::IdToDefMap& DefUseManager::id_to_defs() const {
  id_to_def_map_.clear();
  for (size_t page = 0; page < id_info_pages_.size(); ++page) {
    if (!id_info_pages_[page]) continue;
    for (uint32_t i = 0; i < kPageSize; ++i) {
      if (Instruction* def = id_info_pages_[page][i].def) {
        id_to_def_map_[static_cast<uint32_t>(page << kPageBits) + i] = def;
      }
    }
  }
  return id_to_def_map_;
}

uint32_t DefUseManager::NumUsers(const Instruction* def) const {
  uint32_t count = 0;
  ForEachUser(def, [&count](Instruction*) { ++count; });
  return count;
}

uint32_t DefUseManager::NumUsers(uint32_t id) const {
  return NumUsers(GetDef(id));
}

uint32_t DefUseManager::NumUses(const Instruction* def) const {
  uint32_t count = 0;
  ForEachUse(def, [&count](Instruction*, uint32_t) { ++count; });
  return count;
}

uint32_t DefUseManager::NumUses(uint32_t id) const {
  return NumUses(GetDef(id));
}

std::vector<Instruction*> DefUseManager::GetAnnotations(uint32_t id) const {
  std::vector<Instruction*> annos;
  const Instruction* def = GetDef(id);
  if (!def) return annos;

  ForEachUser(def, [&annos](Instruction* user) {
    if (IsAnnotationInst(user->opcode())) {
      annos.push_back(user);
    }
  });
  return annos;
}

void DefUseManager::AnalyzeDefUse(Module* module) {
  if (!module) return;
  // Analyze all the defs before any uses to catch forward references.
  size_t num_insts = 0;
  uint32_t max_unique_id = 0;
  module->ForEachInst(
      [this, &num_insts, &max_unique_id](Instruction* inst) {
        AnalyzeInstDef(inst);
        ++num_insts;
        max_unique_id = std::max(max_unique_id, inst->unique_id_or_zero());
      },
      true);
  use_records_.reserve(num_insts);
  if (unique_id_to_use_record_.size() <= max_unique_id) {
    unique_id_to_use_record_.resize(size_t{max_unique_id} + 1);
  }
  module->ForEachInst([this](Instruction* inst) { AnalyzeInstUse(inst); },
                      true);
}

void DefUseManager::ClearInst(Instruction* inst) {
  if (FindUseRecord(inst) != nullptr) {
    EraseUseRecordsOfOperandIds(inst);
    const uint32_t result_id = inst->result_id();
    if (result_id != 0) {
      if (IdInfo* info = FindIdInfo(result_id)) {
        // Remove all uses of this inst.
        if (info->users_def_unique_id == inst->unique_id_or_zero()) {
          info->users.clear();
        }
        info->def = nullptr;
      }
    }
  }
}

void DefUseManager::EraseUseRecordsOfOperandIds(const Instruction* inst) {
  // Go through all ids used by this instruction, remove this instruction's
  // uses of them.
  if (UseRecord* record = FindUseRecord(inst)) {
    for (auto use_id : record->used_ids) {
      if (const Instruction* def = GetDef(use_id)) {
        RemoveUser(use_id, def, inst);
      }
    }
    RemoveUseRecord(inst);
  }
}

bool CompareAndPrintDifferences(const DefUseManager& lhs,
                                const DefUseManager& rhs) {
  bool same = true;

  const std::vector<Instruction*> no_users;
  const size_t num_pages =
      std::max(lhs.id_info_pages_.size(), rhs.id_info_pages_.size());
  for (size_t page = 0; page < num_pages; ++page) {
    for (uint32_t i = 0; i < DefUseManager::kPageSize; ++i) {
      const uint32_t id =
          static_cast<uint32_t>(page << DefUseManager::kPageBits) + i;
      const Instruction* lhs_def = lhs.GetDef(id);
      const Instruction* rhs_def = rhs.GetDef(id);
      if (lhs_def != rhs_def) {
        if (rhs_def == nullptr) {
          printf("Diff in id_to_def: missing value in rhs\n");
        }
        if (lhs_def == nullptr) {
          printf("Diff in id_to_def: missing value in lhs\n");
        }
        same = false;
        continue;
      }
      if (lhs_def == nullptr) continue;

      const std::vector<Instruction*>* lhs_users = lhs.UsersOf(lhs_def);
      const std::vector<Instruction*>* rhs_users = rhs.UsersOf(rhs_def);
      if (lhs_users == nullptr) lhs_users = &no_users;
      if (rhs_users == nullptr) rhs_users = &no_users;
      if (*lhs_users != *rhs_users) {
        for (const Instruction* user : *lhs_users) {
          if (std::find(rhs_users->begin(), rhs_users->end(), user) ==
              rhs_users->end()) {
            printf("Diff in id_to_users: missing value in rhs\n");
          }
        }
        for (const Instruction* user : *rhs_users) {
          if (std::find(lhs_users->begin(), lhs_users->end(), user) ==
              lhs_users->end()) {
            printf("Diff in id_to_users: missing value in lhs\n");
          }
        }
        same = false;
      }
    }
  }

  // Every instruction recorded on one side must be recorded on the other with
  // the same ids.
  auto compare_use_records = [&same](const DefUseManager& a,
                                     const DefUseManager& b,
                                     const char* missing_message) {
    auto check = [&](const DefUseManager::UseRecord& record) {
      if (record.inst == nullptr) return;
      const DefUseManager::UseRecord* other = b.FindUseRecord(record.inst);
      if (other == nullptr) {
        printf("%s", missing_message);
        same = false;
      } else if (other->used_ids != record.used_ids) {
        same = false;
      }
    };
    for (const auto& record : a.use_records_) check(record);
    for (const auto& entry : a.aliased_use_records_) check(entry.second);
  };
  compare_use_records(lhs, rhs,
                      "Diff in inst_to_used_ids: missing value in rhs\n");
  compare_use_records(rhs, lhs,
                      "Diff in inst_to_used_ids: missing value in lhs\n");

  return same;
}

}  // namespace analysis
}  // namespace opt
}  // namespace spvtools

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

#ifndef SOURCE_OPT_DEF_USE_MANAGER_H_
#define SOURCE_OPT_DEF_USE_MANAGER_H_

#include <cassert>
#include <memory>
#include <unordered_map>
#include <vector>

#include "source/opt/instruction.h"
#include "source/opt/module.h"
#include "spirv-tools/libspirv.hpp"

namespace spvtools {
namespace opt {
namespace analysis {

// A class for analyzing and managing defs and uses in an Module.
class DefUseManager {
 public:
  using IdToDefMap = std::unordered_map<uint32_t, Instruction*>;

  // Constructs a def-use manager from the given |module|. All internal messages
  // will be communicated to the outside via the given message |consumer|. This
  // instance only keeps a reference to the |consumer|, so the |consumer| should
  // outlive this instance.
  DefUseManager(Module* module) { AnalyzeDefUse(module); }

  DefUseManager(const DefUseManager&) = delete;
  DefUseManager(DefUseManager&&) = delete;
  DefUseManager& operator=(const DefUseManager&) = delete;
  DefUseManager& operator=(DefUseManager&&) = delete;

  // Analyzes the defs in the given |inst|.
  void AnalyzeInstDef(Instruction* inst);

  // Analyzes the uses in the given |inst|.
  //
  // All operands of |inst| must be analyzed as defs.
  void AnalyzeInstUse(Instruction* inst);

  // Analyzes the defs and uses in the given |inst|.
  void AnalyzeInstDefUse(Instruction* inst);

  // Returns the def instruction for the given |id|. If there is no instruction
  // defining |id|, returns nullptr.
  Instruction* GetDef(uint32_t id) {
    const IdInfo* info = FindIdInfo(id);
    return info ? info->def : nullptr;
  }
  const Instruction* GetDef(uint32_t id) const {
    const IdInfo* info = FindIdInfo(id);
    return info ? info->def : nullptr;
  }

  // The traversals below take any callable |f|. |f| may analyze or clear
  // instructions, including the user it is given: the traversal resumes with
  // the next user in unique id order.

  // Runs the given function |f| on each unique user instruction of |def| (or
  // |id|).
  //
  // If one instruction uses |def| in multiple operands, that instruction will
  // only be visited once.
  //
  // |def| (or |id|) must be registered as a definition.
  template <typename F>
  void ForEachUser(const Instruction* def, F&& f) const {
    WhileEachUser(def, [&f](Instruction* user) {
      f(user);
      return true;
    });
  }
  template <typename F>
  void ForEachUser(uint32_t id, F&& f) const {
    ForEachUser(GetDef(id), f);
  }

  // Runs the given function |f| on each unique user instruction of |def| (or
  // |id|). If |f| returns false, iteration is terminated and this function
  // returns false.
  //
  // If one instruction uses |def| in multiple operands, that instruction will
  // be only be visited once.
  //
  // |def| (or |id|) must be registered as a definition.
  template <typename F>
  bool WhileEachUser(const Instruction* def, F&& f) const;
  template <typename F>
  bool WhileEachUser(uint32_t id, F&& f) const {
    return WhileEachUser(GetDef(id), f);
  }

  // Runs the given function |f| on each unique use of |def| (or
  // |id|).
  //
  // If one instruction uses |def| in multiple operands, each operand will be
  // visited separately.
  //
  // |def| (or |id|) must be registered as a definition.
  template <typename F>
  void ForEachUse(const Instruction* def, F&& f) const {
    WhileEachUse(def, [&f](Instruction* user, uint32_t index) {
      f(user, index);
      return true;
    });
  }
  template <typename F>
  void ForEachUse(uint32_t id, F&& f) const {
    ForEachUse(GetDef(id), f);
  }

  // Runs the given function |f| on each unique use of |def| (or
  // |id|). If |f| returns false, iteration is terminated and this function
  // returns false.
  //
  // If one instruction uses |def| in multiple operands, each operand will be
  // visited separately.
  //
  // |def| (or |id|) must be registered as a definition.
  template <typename F>
  bool WhileEachUse(const Instruction* def, F&& f) const;
  template <typename F>
  bool WhileEachUse(uint32_t id, F&& f) const {
    return WhileEachUse(GetDef(id), f);
  }

  // Returns the number of users of |def| (or |id|).
  uint32_t NumUsers(const Instruction* def) const;
  uint32_t NumUsers(uint32_t id) const;

  // Returns the number of uses of |def| (or |id|).
  uint32_t NumUses(const Instruction* def) const;
  uint32_t NumUses(uint32_t id) const;

  // Returns the annotation instrunctions which are a direct use of the given
  // |id|. This means when the decorations are applied through decoration
  // group(s), this function will just return the OpGroupDecorate
  // instruction(s) which refer to the given id as an operand. The OpDecorate
  // instructions which decorate the decoration group will not be returned.
  std::vector<Instruction*> GetAnnotations(uint32_t id) const;

  // Returns the map from ids to their def instructions. The map is rebuilt on
  // every call; use |GetDef| to look up a single id.
  const IdToDefMap& id_to_defs() const;

  // Clear the internal def-use record of the given instruction |inst|. This
  // method will update the use information of the operand ids of |inst|. The
  // record: |inst| uses an |id|, will be removed from the use records of |id|.
  // If |inst| defines an result id, the use record of this result id will also
  // be removed. Does nothing if |inst| was not analyzed before.
  void ClearInst(Instruction* inst);

  // Erases the records that a given instruction uses its operand ids.
  void EraseUseRecordsOfOperandIds(const Instruction* inst);

  friend bool CompareAndPrintDifferences(const DefUseManager&,
                                         const DefUseManager&);

  // If |inst| has not already been analysed, then analyses its definition and
  // uses.
  void UpdateDefUse(Instruction* inst);

 private:
  // What is known about one result id.
  struct IdInfo {
    // The instruction defining the id, or null.
    Instruction* def = nullptr;
    // Unique id of the definition that |users| were recorded against. Users
    // are tied to the defining instruction rather than to the id, so they do
    // not carry over to another instruction registered for the same id.
    uint32_t users_def_unique_id = 0;
    // The instructions using the definition, ordered by unique id. An
    // instruction appears once however many of its operands use the id.
    std::vector<Instruction*> users;
  };

  // The ids an instruction was using when its uses were last analyzed.
  struct UseRecord {
    const Instruction* inst = nullptr;
    std::vector<uint32_t> used_ids;
  };

  // Ids are looked up through a table of fixed-size pages allocated on first
  // use, which keeps the cost of a module with sparse ids proportional to the
  // number of ids it uses.
  static constexpr uint32_t kPageBits = 8;
  static constexpr uint32_t kPageSize = 1u << kPageBits;

  const IdInfo* FindIdInfo(uint32_t id) const {
    const size_t page = id >> kPageBits;
    if (page >= id_info_pages_.size() || !id_info_pages_[page]) return nullptr;
    return &id_info_pages_[page][id & (kPageSize - 1)];
  }
  IdInfo* FindIdInfo(uint32_t id) {
    return const_cast<IdInfo*>(
        static_cast<const DefUseManager*>(this)->FindIdInfo(id));
  }
  IdInfo* GetOrCreateIdInfo(uint32_t id);

  // Returns the users recorded against |def|, or null if there are none.
  const std::vector<Instruction*>* UsersOf(const Instruction* def) const {
    const IdInfo* info = FindIdInfo(def->result_id());
    if (info == nullptr ||
        info->users_def_unique_id != def->unique_id_or_zero()) {
      return nullptr;
    }
    return &info->users;
  }

  // Returns the index in the users of |def| at which iteration resumes after
  // visiting the user at |index|, whose unique id is |user_unique_id|. The
  // visitor may have added or removed users in the meantime.
  size_t NextUserIndex(const Instruction* def, size_t index,
                       uint32_t user_unique_id) const {
    const std::vector<Instruction*>* users = UsersOf(def);
    // Nothing moved, which is the common case.
    if (users != nullptr && index < users->size() &&
        (*users)[index]->unique_id_or_zero() == user_unique_id) {
      return index + 1;
    }
    return FindNextUserIndex(def, user_unique_id);
  }

  // Returns the index of the first user of |def| whose unique id is greater
  // than |user_unique_id|.
  size_t FindNextUserIndex(const Instruction* def,
                           uint32_t user_unique_id) const;

  // Records |user| as a user of |def|, the definition of |id|.
  void AddUser(uint32_t id, const Instruction* def, Instruction* user);

  // Removes |user| from the users of |def|, the definition of |id|.
  void RemoveUser(uint32_t id, const Instruction* def, const Instruction* user);

  // Returns the use record of |inst|, or null if |inst| has not been analyzed.
  UseRecord* FindUseRecord(const Instruction* inst);
  const UseRecord* FindUseRecord(const Instruction* inst) const;

  // Returns the use record of |inst|, creating an empty one if needed.
  UseRecord* FindOrCreateUseRecord(const Instruction* inst);

  // Discards the use record of |inst|, if any.
  void RemoveUseRecord(const Instruction* inst);

  // Analyzes the defs and uses in the given |module| and populates data
  // structures in this class. Does nothing if |module| is nullptr.
  void AnalyzeDefUse(Module* module);

  // Definition and users of each id.
  std::vector<std::unique_ptr<IdInfo[]>> id_info_pages_;

  // Use records. A record is found through the unique id of its instruction;
  // entries of |unique_id_to_use_record_| are one more than an index into
  // |use_records_|, or zero. Records are keyed by instruction address, so an
  // instruction that shares its unique id with one already recorded (a copy)
  // goes to |aliased_use_records_| instead.
  std::vector<UseRecord> use_records_;
  std::vector<uint32_t> free_use_records_;
  std::vector<uint32_t> unique_id_to_use_record_;
  std::unordered_map<const Instruction*, UseRecord> aliased_use_records_;

  // Backing store for |id_to_defs|.
  mutable IdToDefMap id_to_def_map_;
};

template <typename F>
bool DefUseManager::WhileEachUser(const Instruction* def, F&& f) const {
  // Ensure that |def| has been registered.
  assert(def && (!def->HasResultId() || def == GetDef(def->result_id())) &&
         "Definition is not registered.");
  if (!def->HasResultId()) return true;

  size_t index = 0;
  for (;;) {
    const std::vector<Instruction*>* users = UsersOf(def);
    if (users == nullptr || index >= users->size()) break;
    Instruction* user = (*users)[index];
    const uint32_t user_unique_id = user->unique_id_or_zero();
    if (!f(user)) return false;
    index = NextUserIndex(def, index, user_unique_id);
  }
  return true;
}

template <typename F>
bool DefUseManager::WhileEachUse(const Instruction* def, F&& f) const {
  // Ensure that |def| has been registered.
  assert(def && (!def->HasResultId() || def == GetDef(def->result_id())) &&
         "Definition is not registered.");
  if (!def->HasResultId()) return true;

  size_t index = 0;
  for (;;) {
    const std::vector<Instruction*>* users = UsersOf(def);
    if (users == nullptr || index >= users->size()) break;
    Instruction* user = (*users)[index];
    const uint32_t user_unique_id = user->unique_id_or_zero();
    for (uint32_t idx = 0; idx != user->NumOperands(); ++idx) {
      const Operand& op = user->GetOperand(idx);
      if (op.type != SPV_OPERAND_TYPE_RESULT_ID && spvIsIdType(op.type)) {
        if (def->result_id() == op.words[0]) {
          if (!f(user, idx)) return false;
        }
      }
    }
    index = NextUserIndex(def, index, user_unique_id);
  }
  return true;
}

}  // namespace analysis
}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_DEF_USE_MANAGER_H_

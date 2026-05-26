## Question: GitHub Pull Request Workflow

We are working on a team project with a Git/GitHub workflow. A pull request is used to propose changes, review them, and merge them safely.

1. Explain what a GitHub Pull Request is and why a feature branch is usually created before making changes.
2. Write the command to create and switch to a new branch named `new-feature`.
3. After editing files, write the commands to stage and commit changes.
4. Write the command to push the branch to GitHub, and describe what steps happen on GitHub to create the pull request.
5. Explain what reviewers should check before merging.

---

## 中文翻译

### 问题：GitHub Pull Request 工作流程

我们正在用 Git/GitHub 工作流进行团队项目合作。Pull Request（拉取请求）用于提议更改、审查更改并安全地合并更改。

1. 解释什么是 GitHub Pull Request，以及为什么通常在进行更改前先创建功能分支。
2. 写出创建并切换到名为 `new-feature` 的新分支的命令。
3. 编辑文件后，写出暂存和提交更改的命令。
4. 写出将分支推送到 GitHub 的命令，并描述在 GitHub 上创建 Pull Request 的步骤。
5. 解释审查者在合并之前应该检查哪些内容。

---

## 标准解答

### 第1题：GitHub Pull Request 是什么？为什么要先创建功能分支？

**GitHub Pull Request（PR）是什么：**

Pull Request 是 GitHub 提供的一种协作机制，用于将一个分支上的更改**提议合并**到另一个分支（通常是 `main` 或 `develop`）。它的核心功能包括：
- **代码审查（Code Review）**：团队成员可以逐行查看新增/修改的代码，留下评论和建议。
- **讨论与协作**：PR 提供了一个集中的讨论空间，开发者可以解释设计决策，审查者可以提问。
- **自动化检查**：可以集成 CI/CD 工具（如 GitHub Actions），在合并前自动运行测试、代码格式检查等。
- **安全合并**：只有在审查通过、所有检查绿灯之后，才将更改合入主分支，保护主分支的稳定性。

**为什么先创建功能分支：**

功能分支（feature branch）是从主分支（`main`）分叉出来的独立开发线。创建功能分支的原因是：
1. **隔离开发**：新功能的开发在独立分支上进行，不影响主分支的稳定代码，其他团队成员不会因为未完成的代码而受到干扰。
2. **并行开发**：多个开发者可以同时在各自的功能分支上工作，互不干扰。
3. **便于回滚**：如果新功能出现严重问题，只需删除该功能分支，主分支完全不受影响。
4. **清晰的历史记录**：每个功能分支对应一个 PR，使项目的开发历史清晰可追溯。

### 第2题：创建并切换到新分支的命令

```bash
git checkout -b new-feature
```

或使用更现代的语法（Git 2.23+）：

```bash
git switch -c new-feature
```

两者都会：①基于当前所在分支（通常是 `main`）创建新分支 `new-feature`；②立即切换到该新分支。

### 第3题：暂存和提交更改的命令

```bash
# 暂存所有已修改的文件（或指定具体文件名）
git add .

# 提交暂存的更改，并附上描述性提交信息
git commit -m "Add new-feature: brief description of what was changed"
```

**说明：**
- `git add .` 将当前目录下所有修改过的文件加入暂存区（staging area）。也可以用 `git add <filename>` 只暂存特定文件，以避免意外提交不相关的修改。
- `git commit -m "..."` 将暂存区的内容创建为一个新的提交（commit），提交信息应简洁清楚地说明本次更改的内容和目的。

### 第4题：推送分支到 GitHub 及在 GitHub 上创建 PR 的步骤

**推送分支的命令：**

```bash
git push -u origin new-feature
```

`-u`（`--set-upstream`）参数在首次推送时将本地分支与远程分支建立跟踪关系，之后可以直接用 `git push` 和 `git pull` 而无需每次指定分支名。

**在 GitHub 上创建 Pull Request 的步骤：**

1. 推送完成后，打开 GitHub 仓库页面，通常会出现黄色横幅提示 "Compare & pull request"，点击该按钮；或者手动点击 "Pull requests" 标签 → "New pull request"。
2. **选择分支**：确认 base branch（目标分支，通常是 `main`）和 compare branch（来源分支，即 `new-feature`）。
3. **填写 PR 信息**：
   - 标题（Title）：简洁描述本次 PR 的主要改动。
   - 描述（Description）：详细说明做了什么改动、为什么做、如何测试等。
4. **指定审查者**（可选）：在右侧 "Reviewers" 处 @ 相关团队成员。
5. **关联 Issue**（可选）：在描述中用 `Closes #<issue_number>` 关联对应的 Issue。
6. 点击 "Create pull request" 按钮，PR 正式创建。

### 第5题：审查者在合并前应检查的内容

审查者（reviewers）在批准合并之前，应从以下几个维度检查 PR：

1. **功能正确性**：代码是否实现了预期的功能？逻辑是否正确？是否存在明显的 Bug？

2. **代码质量与可读性**：
   - 代码风格是否符合团队规范（如变量命名、注释、缩进）？
   - 函数和模块是否结构清晰、职责单一？
   - 是否有重复代码可以提取为公共函数？

3. **测试覆盖**：
   - 是否为新功能编写了单元测试？
   - 现有的测试是否仍然全部通过（CI 检查绿灯）？
   - 边界情况（edge cases）是否被考虑到？

4. **安全性**：是否引入了安全漏洞（如 SQL 注入、未处理的用户输入、硬编码的敏感信息如密码/API 密钥）？

5. **性能**：是否存在不必要的性能瓶颈（如循环中的重复计算、不必要的数据库查询）？

6. **文档与注释**：公共 API、复杂逻辑是否有足够的文档或注释？`README` 或相关文档是否需要更新？

7. **合并冲突**：PR 是否与目标分支存在冲突？如有，应要求作者先解决冲突再合并。

8. **范围控制**：PR 是否只包含与该功能相关的更改，没有混入无关的修改？过大的 PR 应考虑拆分。

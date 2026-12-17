---
name: no-leading-underscore-names
description: >-
  Enforce the project Python naming convention forbidding function and class names
  that start with a leading underscore (`_`). Use whenever creating, editing,
  refactoring, or reviewing Python code in this workspace.
---

# 禁止函数或类使用 `_` 下划线开头

在本项目中编写、修改、重构或审查任何 Python 代码时，必须严格遵守此命名规范：**所有函数名与类名均不得以单下划线 `_` 开头**。

## 规则明细

1. **禁止项（一律不允许）**
   - 禁止模块级函数以 `_` 开头（如 `def _build_mask():`、`async def _fetch():`）。
   - 禁止类定义以 `_` 开头（如 `class _InternalHelper:`）。
   - 禁止类方法或嵌套函数以 `_` 开头（如 `def _forward_step(self):`）。
2. **唯一豁免项**
   - Python 语言规范内置的双下划线魔术方法（Dunder Methods，格式为 `__xxx__`，如 `__init__`、`__len__`、`__getitem__`、`__iter__`、`__call__`、`__repr__`）不受此限制。
   - 常规变量赋值占位符 `_`（如 `for _ in range(n):` 或解包 `_, mel = ...`）不属于函数或类定义，不在此限制内。
3. **替代命名约定**
   - 不要依赖 `_` 前缀表达“内部辅助”，直接用清晰的动词短语或模块内具体语义命名（例如把 `_sample_one_sample_mask` 改为 `sample_utterance_mask`，把 `_configure_fonts` 改为 `configure_cjk_fonts`）。
   - 若某模块需要明确对外导出的公开 API，可在模块顶部使用 `__all__ = [...]` 显式声明，而不是给内部函数加 `_`。

## 检查与验证步骤

每次新增或修改 `.py` 文件后，执行 AST 检查脚本确认全库零违规：

1. 运行检查脚本 [check_leading_underscore.py](./scripts/check_leading_underscore.py)：
   ```bash
   uv run python .agents/skills/no-leading-underscore-names/scripts/check_leading_underscore.py
   ```
2. 确认输出 `OK: 0 violations` 且退出码为 `0`；若报出违规位置（`文件:行号 函数/类名`），必须重命名后再继续。

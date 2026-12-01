# pairwise-session-crash-snapshot

## 领域

应用开发

## 主题

崩溃恢复快照与多标签写入隔离

## 说明

快照按增量日志追加、恢复按版本向量比对、写入按异步批量落盘。

## 目录

- `desktop/__init__.py`
- `desktop/sessionsnap.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_sessionsnap.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。

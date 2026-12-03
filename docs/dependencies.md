OpenLY 项目规范的一部分。索引与始终生效的短规则见 [CLAUDE.md](../CLAUDE.md)。

## pip 依赖管理

### 镜像源

由于默认 PyPI 源在国内下载速度慢，所有 `pip install` 命令 **必须** 使用清华镜像源：

```bash
pip install <package> -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> **注意**: 使用裸 `pip install <package>` 可能导致下载超时。禁止不加 `-i` 参数直接安装。

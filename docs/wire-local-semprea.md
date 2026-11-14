# 把本机 Semprea 接成 Axo 的一个 provider（接线清单）

`src/axo/llm/local_semprea.py` 已写好并有 3 条守卫，但**尚未接线**。
不接线时它不会被选中。下面是**全部**改动点，一次做完约半天。

## 1. `src/axo/ui/settings_store.py`

```python
PROVIDER_SEMPREA = "semprea"  # 放在 PROVIDER_BUILTIN 旁边
_PROVIDERS = (PROVIDER_OLLAMA, PROVIDER_CLOUD, PROVIDER_BUILTIN, PROVIDER_SEMPREA)
```

再加一个只读属性（与 `is_cloud` 同形状）：

```python
@property
def is_semprea(self) -> bool:
    return self.provider == PROVIDER_SEMPREA
```

以及 `semprea_host: str = "http://127.0.0.1:18740/v1"` 字段 + 序列化/反序列化各一行。

## 2. `src/axo/ui/main_window.py:2210` 附近

在 `elif self._backend_settings.is_cloud:` **之前**插一支：

```python
elif self._backend_settings.is_semprea:
    try:
        self._backend = LocalSempreaBackend(
            model=str(name),
            base_url=self._backend_settings.semprea_host,
            api_key="local",
            context_window=self._model_windows.get(str(name)),
        )
    except (ChatBackendError, ValueError) as exc:
        self._backend = None
        self._set_backend_down(str(exc))
        return
```

**必须放在 cloud 之前**——否则 `is_cloud` 的判定会先命中。

## 3. `src/axo/ui/settings_dialog.py:767` 附近

```python
self.provider_combo.addItem("本机（Semprea 运行层）", PROVIDER_SEMPREA)
```

以及 `:1028` 那组 `cloud = ... / builtin = ...` 后面补 `semprea = provider == PROVIDER_SEMPREA`，
用它控制"地址 / key"这几个控件的显隐（Semprea 只要一个地址，不要 key）。

## 4. 模型清单

`ModelListWorker` 走的是某个 provider；Semprea 这条要么复用 `/v1/models`（运行层已实现，
返回慢半 + 快半两条），要么直接写死 `semprea-4.5b`。**建议复用**，少一处谎。

## 5. 验收（缺一不可）

1. 设置里能选到"Semprea 运行层"，填地址后能列出模型；
2. 发一句话能拿到回答，会话 `model_ref` 前缀是 `semprea/`；
3. **断掉运行层**：顶栏报"后端不可用"，且**断网兜底仍然生效**（这是它区别于把 Semprea
   当 cloud 填的核心理由）；
4. `python -m pytest tests/ -q` 全绿。

## 为什么不写成"随便填个 cloud 地址"

那样协议也通，但：数据不出本机却弹外发提示；兜底逻辑以为云端在、降级链失效。
**V1 最硬的价值就是断网可用，不能用一个配置把它换掉。**

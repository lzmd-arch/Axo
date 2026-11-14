"""设置的读写：**不 import Qt。**

``QSettings`` 换成这个薄封装，图的是可测：界面里最难写的测试就是"设了再读回来
是不是同一个值"，而 ``QSettings`` 在测试里会写到真实注册表、还会在用例之间互相
串。这里只要一个 ``value``/``setValue`` 两方法的鸭子类型（``SettingsBackend``），
测试传个 dict 就够了，本机 ``QSettings`` 由 :mod:`.theme_qt` 适配。

**三条纪律，都是被踩过的坑：**

1. **读到的值一律当作不可信输入。** 注册表可以被手改、被上一个版本写坏、被别的
   程序占用。所以 :meth:`SettingsStore.load` 逐字段兜底、**绝不抛**——`Theme` 的
   构造函数是会抛的（非法色号当场炸），而"设置文件坏了导致程序打不开"是最糟的
   一种失败：用户没有任何办法从界面里修好它。
2. **逐字段兜底，不是整体兜底。** 一个坏色号不该把壁纸选择也一起丢掉。所以是每个
   字段各自回落，而不是"try: 构造 Theme except: 返回默认"。
3. **类型会丢。** ``QSettings`` 在 Windows 上走注册表，读回来的 bool 常常是字符串
   ``"true"``/``"false"``（见 :func:`_as_bool`）。这条 ``memory_window.py`` 里已经
   记过一次了，这里再钉一遍——存浮点数就会在某台机器上变成 ``"0.18"``。
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Protocol

from .. import security_state
from ..passwords import password_record_ok
from ..paths import wallpapers_dir
from ..secrets import protect, unprotect
from ..tts import DEFAULT_SPEECH_ENDPOINT
from .theme import (
    CUSTOM_PRESET,
    DEFAULT_THEME,
    PRESETS,
    Theme,
    clamp_banner_opacity,
    clamp_mode,
    clamp_wallpaper_visible,
    preset_by_key,
)

__all__ = [
    "BOOT_DISPLAY_MODES",
    "BOOT_THEMES",
    "BackendSettings",
    "BootSettings",
    "EXPRESSION_DEFAULT_MODEL",
    "ExpressionSettings",
    "ROUTING_AUTO",
    "ROUTING_CHAT",
    "ROUTING_MODES",
    "ROUTING_TASK",
    "RERANK_HEURISTIC",
    "RERANK_LEARNED",
    "RERANK_MODES",
    "RERANK_OFF",
    "MemorySettings",
    "MusicSettings",
    "ProactiveSettings",
    "ReminderSettings",
    "SETTINGS_APP",
    "SETTINGS_ORG",
    "SecuritySettings",
    "SettingsBackend",
    "SettingsStore",
    "SyncSettings",
    "ToolSettings",
    "wallpaper_file",
]

_DEFAULT_PRESET = PRESETS[0]

#: 键前缀。与 ``main_window`` 直接用的 ``backend/host`` 同一套命名——
#: 两类设置共用一个 ``QSettings``，只是**键的空间分开**：``appearance/*`` 归这里，
#: ``backend/*`` 归 :class:`BackendSettings` 与 ``main_window`` 的 ``last_model``，
#: ``tools/*`` 归 :class:`ToolSettings`，``memory/*`` 归 :class:`MemorySettings`，
#: ``reminders/*`` 归 :class:`ReminderSettings`，
#: ``app/*`` 归"这台机器"（见 :data:`_K_DATA_ROOT`）。
#: 不加前缀混着放的话，"哪些键属于外观"就只能靠 grep 回答。
_NS = "appearance"
_K_PRESET = f"{_NS}/preset"
_K_ACCENT = f"{_NS}/accent"
_K_MODE = f"{_NS}/mode"
_K_WALLPAPER = f"{_NS}/wallpaper"
_K_VISIBLE = f"{_NS}/wallpaper_visible"
_K_BANNER_TEXT = f"{_NS}/banner_text"
_K_BANNER_OPACITY = f"{_NS}/banner_opacity"
_K_MOTION = f"{_NS}/motion"

_K_BACKEND_HOST = "backend/host"
_K_ALLOW_REMOTE = "backend/allow_remote"
_K_PROVIDER = "backend/provider"
_K_CLOUD_BASE_URL = "backend/cloud_base_url"
_K_CLOUD_PRESET = "backend/cloud_preset"
#: **盘上存的不是 key 本身**：Windows 是 DPAPI 密文的 base64，macOS 只留一个
#: ``keychain:v1`` 标记。见 :mod:`axo.secrets` 与下面 :meth:`SettingsStore.load_backend`。
_K_API_KEY = "backend/api_key"
#: 内置 llama.cpp 用的 GGUF 文件（用户自己选；默认可以是 Ollama 的 blob 文件——
#: 那只是一个文件，不需要 Ollama 在跑）。
_K_LOCAL_MODEL = "backend/local_model_path"
_K_LOCAL_CONTEXT = "backend/local_context"

_K_READ_ROOTS = "tools/read_roots"
_K_CLOUD_VISION = "tools/cloud_vision"
_K_AUDIO_IN = "tools/audio_in"
_K_ROUTING_MODE = "tools/routing_mode"
_K_EXPRESSION_ENABLED = "expression/enabled"
_K_EXPRESSION_MODEL = "expression/model"
_K_EXPRESSION_TEMPLATES = "expression/templates"
_K_BOOT_ENABLED = "boot/enabled"
_K_BOOT_THEME = "boot/theme"
_K_BOOT_SPEED = "boot/speed"
_K_BOOT_CONFIRM = "boot/require_confirm"
_K_BOOT_SKIP = "boot/allow_skip"
_K_BOOT_SOUND = "boot/sound"
_K_BOOT_DISPLAY = "boot/display"
_K_BOOT_LAST_DAY = "boot/last_day"

_K_WRITE_ROOTS = "tools/write_roots"
_K_WEB_ENABLED = "tools/web_enabled"
_K_WEB_REQUIRE_APPROVAL = "tools/web_require_approval"
_K_ALLOW_COMMANDS = "tools/allow_commands"
_K_WEATHER_ENABLED = "tools/weather_enabled"
_K_SPEECH_ENABLED = "speech/enabled"
_K_SPEECH_VOLUME = "speech/volume"
_K_SPEECH_VOICE = "speech/voice"
_K_SPEECH_BUNDLED = "speech/bundled"
_K_SPEECH_BASE_URL = "speech/base_url"
_K_SPEECH_AUTOSTART = "speech/autostart"
_K_SPEECH_COMMAND = "speech/launch_command"
_K_PROACTIVE_SOURCE = "proactive/source"
_K_PROACTIVE_NEWS_QUERY = "proactive/news_query"
_K_PROACTIVE_ALLOW_TOOLS = "proactive/allow_tools"
_K_PROACTIVE_WEATHER_CITY = "proactive/weather_city"
_K_SPEECH_SEGMENTED = "speech/segmented"
_K_SPEECH_CALL_IDLE = "speech/call_idle_hangup_s"

_K_TASK_MEMORY = "memory/task_memory"
_K_PROPOSE_ENABLED = "memory/propose_enabled"
_K_GRAPH_CHANNEL = "memory/graph_channel"
_K_RERANK = "memory/rerank"
_K_RECALL_MIN_SCORE = "memory/recall_min_score"
_K_CONSOLIDATION_ENABLED = "memory/consolidation_enabled"
_K_CONSOLIDATION_INTERVAL_S = "memory/consolidation_interval_s"

#: 同步：只存非机密配置。证书私钥口令、设备 token、记忆专用密钥都不在这里。
_K_BUS_ENABLED = "bus/enabled"
_K_BUS_INTERVAL = "bus/interval_s"
_K_SECURITY_AUTO_LOCK = "security/auto_lock_enabled"
_K_SECURITY_IDLE = "security/idle_timeout_s"
_K_SECURITY_PASSWORD = "security/password_verifier"
_K_SECURITY_RECOVERY = "security/recovery_verifier"
_K_SYNC_ENABLED = "sync/enabled"
_K_SYNC_PORT = "sync/port"
_K_SYNC_LAN_ENABLED = "sync/lan_enabled"
_K_SYNC_LAN_CIDRS = "sync/lan_cidrs"
_K_SYNC_TAILSCALE = "sync/tailscale_enabled"
_K_SYNC_TAILSCALE_SAME_USER = "sync/tailscale_same_user_only"
_K_SYNC_MAX_DEVICES = "sync/max_devices"
_K_SYNC_SERVER_NAME = "sync/server_name"

#: 本地音乐库：根目录是用户选的绝对路径；在线歌词只发曲目元数据。
_K_MUSIC_ROOT = "music/root"
_K_MUSIC_SCAN_ON_START = "music/scan_on_start"
_K_MUSIC_ONLINE_LYRICS = "music/online_lyrics"
_K_MUSIC_VOLUME = "music/volume"

#: 键名与字段名**逐字对应**（``memory/task_memory`` 那一套）：读的人不必在脑子里做一次
#: 映射，而测试那边的"两个键各跑一遍同一张表"也能靠 ``key.split("/")[-1]`` 拿到字段。
_K_WAKE_ON_ALERT = "reminders/wake_on_alert"
_K_SPEAK_ON_ALERT = "reminders/speak_on_alert"
_K_AUTOSTART = "reminders/autostart"

#: **主动搭话**那一族的四个键。与提醒分开：提醒管的是"到点那一刻"，这一族管的是
#: "她自己找上来"——两件事的边界数也不是一回事。
_K_PROACTIVE_ENABLED = "proactive/enabled"
_K_PROACTIVE_MIN_GAP = "proactive/min_gap_minutes"
_K_PROACTIVE_MAX_PER_DAY = "proactive/max_per_day"
_K_PROACTIVE_QUIET_FROM = "proactive/quiet_from"
_K_PROACTIVE_QUIET_TO = "proactive/quiet_to"

#: **这台机器**级别的两个键。与上面四族分开，因为它们不是"某一块功能怎么跑"，
#: 而是"程序自己住哪、用户看过说明没有"。
#:
#: ``app/data_root`` 是**记忆与数据放在哪个目录**（绝对路径字符串；空串 = 没设过，
#: 用默认）。它是"删掉程序重新解压一份新的，记忆还在"的全部机制——注册表在
#: ``HKCU`` 下，与程序目录毫无关系。
_K_DATA_ROOT = "app/data_root"
_K_ONBOARDING_DONE = "app/onboarding_done"

#: ``QSettings`` 的组织名与应用名。
#:
#: **从这里公开出去**（原来是 ``ui/main_window.py`` 里的私有常量）：现在有两个
#: 地方要建 ``QSettings``——``ui/app.py`` 在**建主窗口之前**读一次位置指针，而
#: ``MainWindow`` 建那个真正长期使用的。两处各写一份字符串的话，改了其中一处就会
#: 变成"启动时读的是 A，运行时读写的是 B"，症状是"设置改了不生效"。
SETTINGS_ORG = "Axo"
SETTINGS_APP = "axo"

#: 与 :data:`~axo.llm.ollama.DEFAULT_OLLAMA_HOST` 同值。
#: **刻意在这里再写一遍而不是 import 过来**：本模块是纯数据层，不该把
#: ``llm`` 包（连带 httpx）拉进 import 图；而这条值一变，那边的默认值也就没意义了。
#: ``test_settings_store.py`` 断言两者一致。
DEFAULT_HOST = "http://127.0.0.1:11434"

#: 与 :data:`~axo.llm.openai_compat.DEFAULT_OPENAI_BASE_URL` 同值，
#: 理由与 :data:`DEFAULT_HOST` 完全一样（纯层不 import 那个包，所以写两遍，
#: 由 ``test_settings_store.py`` 断言一致）。
DEFAULT_CLOUD_BASE_URL = "https://api.deepseek.com/v1"

#: 后端类型。**是"这一类后端"而不是"哪一个厂牌"**：``cloud`` 底下换 DeepSeek、
#: OpenRouter 还是自建的 vLLM，都还是 ``cloud``。
PROVIDER_OLLAMA = "ollama"
PROVIDER_CLOUD = "cloud"
#: **随包的 llama.cpp**：软件自己拉起 ``llama-server``，不经过 Ollama。
#: 与 ``ollama`` 的区别是"谁提供这个运行时"，不是"模型在不在本机"——两者都在本机。
PROVIDER_BUILTIN = "builtin"
#: **本机 Semprea 运行层**：一个端口、一套 OpenAI 语义，由它去管慢半来源、五档降级与融合。
#: 与 ``cloud`` 的区别是"数据不出本机、且断网兜底仍然生效"。
PROVIDER_SEMPREA = "semprea"
_PROVIDERS = (PROVIDER_OLLAMA, PROVIDER_CLOUD, PROVIDER_BUILTIN, PROVIDER_SEMPREA)

#: Semprea 运行层的默认地址（与 `runtime/semprea/config.py` 的默认端口一致）。
DEFAULT_SEMPREA_HOST = "http://127.0.0.1:18740/v1"

#: 内置运行时的默认上下文（与 qwen3-4b 在 Ollama 那条链上的 8k 对齐）。
DEFAULT_LOCAL_CONTEXT = 8192


@dataclass(frozen=True)
class CloudPreset:
    """一个**具名的**云端服务商预设。

    存在的理由不是省一次复制粘贴，而是把"换引擎"变成用户能看见的一个开关：
    :class:`BackendSettings` 的 ``cloud_preset`` 记住用户选的是哪一家，界面据此
    显示名字；URL 只是它的一个属性。自定义地址仍允许——那是 ``custom`` 这一档，
    预设列表之外的东西不该被堵死。

    Attributes:
        key: 落进设置的稳定标识（**不是下标**，顺序会变）。
        label: 设置页里显示的名字。
        base_url: OpenAI 兼容端点的根，**带 ``/v1``**。
        note: 一句话说明这一家的定位，显示在预设下面。
    """

    key: str
    label: str
    base_url: str
    note: str = ""


#: 具名预设。**顺序即显示顺序，第一项是默认。**
CLOUD_PRESETS: tuple[CloudPreset, ...] = (
    CloudPreset(
        "deepseek",
        "DeepSeek（默认）",
        DEFAULT_CLOUD_BASE_URL,
        "日常对话与联网搜索/Fetch；同一把 key 可调官方 Search/Fetch 端点。",
    ),
    CloudPreset(
        "kimi",
        "Kimi（Moonshot，长上下文备用）",
        "https://api.moonshot.cn/v1",
        "长上下文记忆回放备用；换引擎不换库——记忆与嵌入都留在本机。",
    ),
)

#: 用户手填地址的那一档。不是预设，但要是 ``cloud_preset`` 的一个合法取值。
CLOUD_PRESET_CUSTOM = "custom"


def cloud_preset_by_key(key: str) -> CloudPreset | None:
    """按 key 取预设；``custom`` 或不认识的 key 返回 ``None``。"""
    for preset in CLOUD_PRESETS:
        if preset.key == key:
            return preset
    return None


def cloud_preset_for_url(base_url: str) -> str:
    """按地址反推预设 key；对不上任何预设时返回 :data:`CLOUD_PRESET_CUSTOM`。

    用于读旧设置：``cloud_preset`` 这个键是后加的，升级前用户手里只有地址。
    按地址认出来比把所有人都降级成 ``custom`` 更接近事实。
    """
    normalized = base_url.strip().rstrip("/")
    for preset in CLOUD_PRESETS:
        if preset.base_url.rstrip("/") == normalized:
            return preset.key
    return CLOUD_PRESET_CUSTOM


class SettingsBackend(Protocol):
    """``QSettings`` 用得到的那两个方法。**故意只要两个。**"""

    def value(self, key: str, default: object = ...) -> object: ...

    def setValue(self, key: str, value: object) -> None: ...  # noqa: N802 (Qt 命名)


@dataclass(frozen=True)
class BackendSettings:
    """后端设置。

    **两类后端共用这一份，而不是两个 dataclass。** 换后端是一个开关，不是两套配置
    并存——两个 dataclass 会让"当前用的是哪一类"这个问题有两个答案（哪一个非空？）。

    ``host`` 是空串时用 :data:`DEFAULT_HOST`。

    Attributes:
        provider: :data:`PROVIDER_OLLAMA` 或 :data:`PROVIDER_CLOUD`。读到别的值一律
            回落本机 Ollama：那意味着设置是在更新的版本里写的，而"以为在用云端、
            实际在连本机"比"以为在用云端、实际报了错"危险得多。
        host: Ollama 服务地址。**只在 provider 是 ollama 时有意义。**
        allow_remote: 是否允许连非本机地址。

            **这是 :func:`~axo.llm.ollama._client` 那道护栏的开关**：不勾它，
            非本机 host 会直接抛 ``ChatBackendError``。所以设置窗口里放了 host 输入框就
            必须同时放这个勾选框——否则那是个"填了就一定报错"的字段。
        cloud_base_url: 云端 OpenAI 兼容端点的根，如 ``https://api.deepseek.com/v1``。
            **不与 ``host`` 复用同一个键**：``host`` 被"只连本机"那道护栏盯着、界面上
            也写着"Ollama 地址"，复用会让"切回 Ollama 时输入框里躺着 DeepSeek 的 URL"
            变成常态。
        api_key: **明文。** 盘上是 DPAPI 密文或 Keychain 标记（见 :mod:`axo.secrets`），
            加解密只在 :class:`SettingsStore` 里发生一次——两处解密点迟早会漂。
    """

    provider: str = PROVIDER_OLLAMA
    host: str = DEFAULT_HOST
    allow_remote: bool = False
    cloud_base_url: str = DEFAULT_CLOUD_BASE_URL
    #: Semprea 运行层地址。**只允许本机**（后端构造时会拒远程）。
    semprea_host: str = DEFAULT_SEMPREA_HOST
    cloud_preset: str = CLOUD_PRESETS[0].key
    """用户选的是哪一家（:data:`CLOUD_PRESETS` 的 key 或 :data:`CLOUD_PRESET_CUSTOM`）。

    **它是"选的是谁"，不是"地址是什么"**：地址可以被手改，预设名不该因此丢失。
    读旧设置时这个键不存在，按地址反推（:func:`preset_for_url`）。
    """
    api_key: str = ""

    local_model_path: str = ""
    """``PROVIDER_BUILTIN`` 时要加载的 GGUF 文件。空串 = 还没选。"""

    local_context: int = DEFAULT_LOCAL_CONTEXT
    """``PROVIDER_BUILTIN`` 的上下文窗口。**由软件自己定**（llama-server 的 ``-c``），
    改这里要同时重建运行时——它只在启动时读一次。"""

    @property
    def is_semprea(self) -> bool:
        return self.provider == PROVIDER_SEMPREA

    @property
    def is_cloud(self) -> bool:
        """界面与主窗口问"现在是云端吗"的唯一入口——别在各处比字符串。"""
        return self.provider == PROVIDER_CLOUD

    @property
    def is_builtin(self) -> bool:
        """是不是用随包的 llama.cpp（不是 Ollama、也不是云端）。"""
        return self.provider == PROVIDER_BUILTIN


#: 语域自动切换。**默认**——每一轮按这句话自己判。
ROUTING_AUTO = "auto"
#: 始终闲聊：只声明只读工具，改状态的动作永远不出现。
ROUTING_CHAT = "chat"
#: 始终任务：每轮都声明全量工具。
ROUTING_TASK = "task"
ROUTING_MODES = (ROUTING_AUTO, ROUTING_CHAT, ROUTING_TASK)
"""钉住语域的三种取值。**存在是为了"让语域可见"这件事真的可解释**：自动切换在
少数场合（尤其迟滞）会让用户觉得"她刚才明明能干活，怎么又不干了"。钉住之后行为
完全可预期，代价是另一侧的语域永远不出现。"""


#: 表达层默认用的小模型。**本版只支持 Ollama 里的名字**——随包 llama.cpp 只能同时
#: 跑一个模型（主对话那个），换模型要再起一个实例与一份显存，8 GB 卡上不划算。
#: 用户装过 Ollama 时这是最省事的路；没装的话表达层会退回草稿并说一句为什么。
EXPRESSION_DEFAULT_MODEL = "qwen2.5:0.5b"


@dataclass(frozen=True)
class ExpressionSettings:
    """分离表达层（实验）。

    Attributes:
        enabled: 开不开。**默认关**：打开意味着每轮多一次本地模型调用，而且这一轮
            的主模型文本**先不显示**、等渲染完再一起出来。关着时行为与以前逐字节
            相同（主窗口直接接流式文本，不经过这一层）。
        model: 渲染用的 Ollama 模型名。空串 = :data:`EXPRESSION_DEFAULT_MODEL`。
        templates: 先查模板库（Phase 2）。**默认关**：模板是"中性形状"，不是人格措辞；
            打开后命中模板的那一轮不调模型，也就拿不到模型对这句话的措辞。
    """

    enabled: bool = False
    model: str = ""
    templates: bool = False


BOOT_DISPLAY_MODES = ("always", "daily", "session")
"""启动动画的播放频率。``session`` 每个进程一次，``daily`` 每天一次。"""

BOOT_THEMES = ("warm", "dark")


@dataclass(frozen=True)
class BootSettings:
    """六幕启动动画。

    Attributes:
        enabled: 开不开。关掉 = 退回原来的单段开屏（不是"没有开屏"）。
        theme: ``warm`` / ``dark``；只影响配色，幕表共用。
        speed: 0.5–2.0，只缩放每幕的视觉时长。
        require_confirm: 确认幕是否等 Enter/空格/点击；关掉就自动前进。
        allow_skip: 是否显示「跳过」并响应 Esc。
        sound: 是否播程序生成的提示音（无设备时静默）。
        display: ``always`` / ``daily`` / ``session``；``last_day`` 记最近一次
            ``daily`` 播放的日期。
    """

    enabled: bool = True
    theme: str = "warm"
    speed: float = 1.0
    require_confirm: bool = True
    allow_skip: bool = True
    sound: bool = True
    display: str = "always"
    last_day: str = ""


@dataclass(frozen=True)
class ToolSettings:
    """工具设置。P3a 只有一项。

    Attributes:
        read_roots: ``read_file`` 允许读的目录。**空元组 = 那个工具被禁用**——
            这不是"给个默认目录"，而是"用户没授权过任何地方"。默认 cwd 或 home
            读起来像体贴，实际是替用户做了一个他从没做过的授权决定
            （见 :mod:`~axo.agent.fs`）。

            存的是**绝对路径字符串**（用户是拿文件对话框挑的），读回来时才变成
            ``Path``。
        cloud_vision: **当前云端模型看得见图吗**——由用户声明。

            这一项存在的唯一原因是**云端问不到能力**：本机 Ollama 会在 ``/api/show``
            里报 ``vision``，而 OpenAI 兼容的 ``/models`` 什么都不报。没有它的话，
            "屏幕识别"在云端这条路上永远不出现（默认走"问不到就是看不见"），而用户
            没有任何地方能纠正这个判断。

            默认 ``False``：勾上等于一次**用户声明**，而不是我们的猜测。按模型名猜
            （名字里有 ``vl``/``vision`` 就算）看起来省事，但猜错的方向是"模型收到一张
            它看不了的图然后 400"，而那个失败发生在用户点完确认卡片之后。

            它**不改变**图能不能寄出去（那是 ``llm/openai_compat.py`` 的事），只决定
            ``look_at_screen`` 登不登记。
    """

    read_roots: tuple[Path, ...] = ()
    write_roots: tuple[Path, ...] = ()
    """允许**写**的目录。**默认空 = 写入工具不登记。** 与 :attr:`read_roots` 分开：
    读是看，写是改，一次授权不该自动扩成另一次。数据根（记忆库/设置/日志）永远
    被拒绝，即使它在某个写根底下。"""
    weather_enabled: bool = True
    """允许查天气（内置，用 Open-Meteo，不需要 key）。

    **默认开**：用户点名要的小功能，只把城市名发出去；关掉之后天气工具不登记。"""
    allow_commands: bool = False
    """允许模型在本机执行命令。**默认关**——这是权限面最大的一格，用户要显式打开。
    打开后每次执行仍然逐次确认。"""
    web_enabled: bool = False
    """允许联网搜索与抓取。**默认关**：这是出网行为，URL 会离开本机。"""
    web_require_approval: bool = False
    """每次联网都确认一次（给在意隐私的人）。默认关，只保留总开关。"""
    cloud_vision: bool = False
    audio_in: bool = False
    routing_mode: str = ROUTING_AUTO
    """语域：``auto`` / ``chat`` / ``task``。

        ``auto`` 是默认：每一轮按用户这句话判（规则层），跨轮带迟滞。另外两档把
        语域**钉住**——用户明确要求"有时候她刚才还能干活，怎么又不动了"不再发生，
        代价是另一侧的语域在这一档里永远不出现。

        斜杠命令（``/task`` / ``/chat``）仍然临时覆盖它：显式指定比设置更近。
        """
    """**当前模型听得见原声吗**——由用户声明，与 :attr:`cloud_vision` 同一族。

        本机 Ollama 恒为假（协议不收音频，实测）；OpenAI 兼容那条路问不到能力，
        所以判断只能来自用户这一格。勾上 = 语音那一轮**原声直进模型**（连同转写
        文字一起）；不勾 = 转写文字发出去（现状）。默认关：勾上是一次声明，不是
        我们的猜测。
        """


@dataclass(frozen=True)
class SpeechSettings:
    """语音输出（她开口）的设置。**与提醒那两个开关正交**，别混：

    * ``reminders/speak_on_alert`` 管的是"到点**要不要由她生成**一句话"（那句进不进对话区）；
    * 这一族管的是"她的话**出不出声**"。

    两个都开 = 到点那句念出来；只开前者 = 那句只出字；只开后者 = 语音回合她开口回答。
    混成一个开关的话，"关掉朗读"会把提醒那条接缝一起关掉——而它们该各自有逃生口。

    Attributes:
        enabled: 出不出声。**默认开**：做这一整批的理由就是"让她开口"，而且它只在
            两类时刻响（用户**说话**那一轮的回复、到点那句），打字问一句不响。
            每次响是可预期的，那就该默认开——"到点了不出声，这个功能就等于不存在"
            （``ReminderSettings.speak_on_alert`` 默认开是同一个理由）。
        volume: 0–100。**应用级**（不是每次朗读级）：音量是这台机器的事，不是这条
            消息的事；做成每次级的话，"她当时多大声"会变成一条无从判断的历史事实。
        voice: 音色名（``models/voices/`` 下的目录名）。空串 = 随包千岁音色。
            **用户自己选**（设计里那条"要不要让用户选声音"的待决：要——「她」的声音是
            这个产品的脸之一，而 ``getVoices()`` 那种系统清单在不同机器上差得远，
            自己放参考音才可预期）。
        bundled: 优先使用随包 ZipVoice（默认开）。关掉才连外部组件；包内没有 TTS 资产
            时这一位没有作用，仍然走 ``base_url``。
        base_url: 语音组件（离线克隆 TTS 那个独立程序）的根地址。
        autostart: **程序启动时把组件拉起来**（默认关）。组件仍是独立进程，这一项只是
            "替你按一下启动"：先探端口，没在跑才拉；退出时只收自己拉的那个。
        launch_command: 启动命令（一个 ``.bat`` / ``.cmd`` / ``.exe`` 的路径）。
            空串 = 不自动启动——**不猜路径**：组件装在哪儿是用户的事，
            而猜错一个路径的后果是每次开机多一行错。
        segmented: **分段语音（实验）**：说话停顿一下自动结束并提交，不必再按一次
            麦克风。默认关——端点检测在安静房间里好用，在嘈杂环境里还需要用户
            自己按停；等实测过一批再考虑默认开。
        call_idle_hangup_s: 通话中多久没有任何动静就自动挂断（秒）。默认 90。
            它不是隐私边界（麦克风只在聆听时开），只是别让忘了挂的通话永远占着
            麦克风与识别线程。
    """

    enabled: bool = True
    volume: int = 80
    voice: str = ""
    bundled: bool = True
    base_url: str = DEFAULT_SPEECH_ENDPOINT
    autostart: bool = False
    launch_command: str = ""
    segmented: bool = False
    call_idle_hangup_s: int = 90


@dataclass(frozen=True)
class MusicSettings:
    """本地音乐库。

    Attributes:
        library_root: 用户选的音乐文件夹（绝对路径）。``None`` = 还没选。
            **它不在数据根底下**：搬数据根不该搬走几十 GB 的音乐，所以这里存的是
            用户盘上的绝对路径。
        scan_on_start: 启动时后台扫一遍。默认开——不扫的话打开的是一份空列表。
        online_lyrics: 本地没有歌词时问 LRCLIB。默认关：那是一次出网请求，
            只发曲名/艺术家/专辑/时长，但要不要发是用户的事。
        volume: 0–100，应用级。
    """

    library_root: Path | None = None
    scan_on_start: bool = True
    online_lyrics: bool = False
    volume: int = 80


@dataclass(frozen=True)
class BusSettings:
    """常驻总线 daemon。

    Attributes:
        enabled: 启动时拉起 ``python -m axo.busd``。默认开——总线要一直醒着才有意义；
            打包版没有解释器可跑 ``-m``，那条路会明确不启动并在状态里说原因。
        interval_s: daemon 醒一次的间隔。改它要重启 daemon 才生效。
    """

    enabled: bool = True
    interval_s: int = 60


DEFAULT_RECALL_MIN_SCORE = 0.25
"""召回的最低融合分：低于它的记忆**不注入上下文**。

**0.25 是 2026-11-05 在 40 条真实提问上重标的结果，不是拍的。**
``tools/eval_recall_threshold.py --sweep 0.20,0.25,0.30`` 在**同一份 SQLite 快照**上扫：

* **0.20**：support 至少一条 100%（28/28）；none 注入 <5 的只有 50%（6/12），
  中位 4.5、最大 5——一半陌生话题仍注满槽位；
* **0.25**：support 仍是 100%（28/28）；none 注入 <5 的 83.3%（10/12），
  中位 2、最大 5；
* **0.30**：support 96.4%（27/28，掉一条）；none 91.7%（11/12），中位 1.5、最大 5。

取 **0.25**：在 support 不掉的前提下把 none 的满槽从 6/12 压到 2/12；再抬到 0.30
要多付一条 support，换来的 none 只多一条。样本只有 40 条，**再改要另写预注册并
扩大样本**，别在 40 条上继续调。
"""


RERANK_OFF = "off"
RERANK_HEURISTIC = "heuristic"
RERANK_LEARNED = "learned"
RERANK_MODES = (RERANK_OFF, RERANK_HEURISTIC, RERANK_LEARNED)
"""第二段重排的档位。默认关；打开是显式的实验选择。"""


@dataclass(frozen=True)
class MemorySettings:
    """记忆设置。

    Attributes:
        task_memory: 用不用 :class:`~axo.memory.policy.TaskPolicy`
            ——调过工具的那一轮合成一条，正文是回答。

            **默认关。** 与工具设置里"模型自分类默认关"同一姿态：这是新的入库
            *语义*，不是新的开关灯，先不替用户做主。关着的时候写入路径与 P1 逐字段
            相同（:class:`~axo.memory.policy.PerItemPolicy`），所以这个
            字段取假不是"少一个功能"，是"和上一个版本一样"。

            **开关是加法**：打开之后没调工具的轮次照旧逐条记——判据只有"这一轮有没有
            工具轨迹"这一条（见 :class:`TaskPolicy`）。
        propose_enabled: 允不允许**外部客户端提议写入**（MCP 的 propose 队列）。

            **默认关，而且关着的时候没有任何路径会创建消费者。** 与 task_memory
            不同，这一项开的不是"记什么"，而是"别人能不能往我的记忆库里放东西"：
            提议进队列、门控判定、只有 accepted 才落库，但**闸门之外还有一个前提**
            ——用户得先说要。默认关意味着装好就是只读版，打开它必须是一次显式操作。

            判据与阈值冻结在 BioSNN 侧的计划书 §9.1（2026-10-31），本仓的
            ``axo/propose_consumer.py`` 抄的是同一组常量；两边改一处不改另一处的
            症状是"界面上说 0.90，实际按别的数拒"，界面上一点异常都看不出来。
        graph_channel: 召回用不用联想通道（沿关联图扩散一步）。

            **默认关，而且这一版建议就让它关着。** 与上面那一项不同，这一条不是
            "先不替用户做主"，是**量出来的**：金标准语料上一档扫描里四项指标没有
            一项变好，AUC 从 0.9093 掉到 0.8450（``benchmarks/gold/CORPUS.md`` 的
            「联想腿」那页有两套语料上互相印证的负结果）。开关留着是因为"在真实库上
            是不是也这样"还没有答案——那要用户自己的数据。

            **它只改召回，不改图的建立。** 图建不建、什么时候重建，是另一个问题
            （见「设置 → 记忆」里的「重建联想」那一行）。
        consolidation_enabled: 跑不跑**睡眠巩固**（后台定时把已有的记忆重新认一遍，
            认出来的那些 ``reinforce_count + 1``，改库之前拍一份整库快照）。

            **默认开，这是本仓唯一一个默认开的"会自己改库"的开关。** 与上面两项
            同一姿态本来该是"先不替用户做主"，但这一项不同：巩固的全部产出是一个
            只增不减的计数（``reinforce_count``，记忆详情里显示"巩固 N 次"），它
            **不改变任何一条记忆的内容、不参与召回打分**——所以"开着"最坏是白花
            一点 cpu，而"关着"意味着这个功能在用户从没听说过它的情况下永远不运行。
            真正的风险（无人值守改库）由快照与逐簇事务兜着，见
            ``memory/consolidation.py`` 的模块文档。

            关掉它**不关门动那条路**：托盘与设置页的「立即巩固」照跑——那一下是
            用户当场要的，与"要不要每天自动跑一次"是两件事。
        consolidation_interval_s: 两次自动巩固之间隔多久（秒）。**86400（一天）
            是占位值，没有实测依据**——周期该多长取决于真实使用节奏下一轮要跑多久、
            快照攒多快，那要用户自己的库跑上一阵才有数。所以设置页把它摆在明面上，
            而不是写死在这里。下限 60 秒（``consolidation_scheduler.MIN_DELAY_MS``
            同值），再往下没有意义：一轮本身可能跑几分钟。
        recall_min_score: 召回的最低融合分，低于它的记忆不注入上下文。

            **默认 0.25 是 2026-11-05 在 40 条真实提问上重标的**（见
            :data:`DEFAULT_RECALL_MIN_SCORE`）：support 不掉（28/28），none 注入 <5
            从 0.20 的 50% 提到 83.3%。调高会更严格（可能丢半句相关的记忆），
            调低会更宽松（陌生话题又开始往上下文里塞东西）。设置页给的是 0.10–0.60。
    """

    task_memory: bool = False
    propose_enabled: bool = False
    graph_channel: bool = False
    rerank_mode: str = RERANK_OFF
    """第二段重排：``off`` / ``heuristic`` / ``learned``。

    **默认关。** ``heuristic`` 是不训练的字面特征（BM25/数字/实体/首段名次）；
    ``learned`` 是 LoCoMo 英文上按对话留一训练出的线性模型，只在英文基准上验过。
    中文/真实库上的效果要另写预注册，所以这里不替用户默认打开。
    """
    recall_min_score: float = DEFAULT_RECALL_MIN_SCORE
    consolidation_enabled: bool = True
    consolidation_interval_s: int = 86_400


@dataclass(frozen=True)
class SecuritySettings:
    """应用锁的持久化状态。**设备身份不在其中**：它住在数据根的 identity 文件里。

    ``password_verifier``/``recovery_verifier`` 是 PBKDF2 记录，不是明文；启动自检
    只验记录格式，真实密码由启动闸门/锁屏输入校验。
    """

    auto_lock_enabled: bool = True
    idle_timeout_s: int = 900
    password_verifier: str = ""
    recovery_verifier: str = ""

    #: ``"ok"`` 或 ``"corrupt"``。``"corrupt"`` = 数据根里的
    #: ``security/state.json`` 存在但读不出来。**闸门必须失败关闭**，不能把这
    #: 种情况当成首次启动——否则删坏一个文件就换来一次重设密码的机会。
    storage: str = "ok"

    @property
    def has_password(self) -> bool:
        return bool(self.password_verifier) and self.storage != "corrupt"

    @property
    def has_recovery(self) -> bool:
        return bool(self.recovery_verifier)


@dataclass(frozen=True)
class SyncSettings:
    """桌面 MemoryBridge 的非机密配置。

    **默认关闭。** 开启 = 在用户机器上起一个监听端口，只能由用户显式要求。
    证书、设备 token、记忆专用密钥都不在这里；它们分别由 DPAPI 与
    ``sync/authority.sqlite3`` 管。
    """

    enabled: bool = False
    port: int = 47_831
    lan_enabled: bool = True
    lan_cidrs: tuple[str, ...] = ()
    tailscale_enabled: bool = False
    tailscale_same_user_only: bool = True
    max_devices: int = 4
    server_name: str = ""


@dataclass(frozen=True)
class ProactiveSettings:
    """主动搭话：**她自己找上来的三个边界数**，外加一个总开关。

    默认值照抄 :mod:`axo.agent.proactive_chat` 里那一组（那里是判定的唯一实现，这里是
    落盘的那一份）——**两处必须一致**，写歪一处的症状是"设置页显示 20 分钟，判定按
    别的数走"，而界面上一点异常都看不出来。

    Attributes:
        enabled: 总开关。**默认开**——它是这一批的主体，默认关等于没做。先例是
            :attr:`ReminderSettings.speak_on_alert`："会自己动"的开关默认开，但必须
            留一个能关掉它的地方（慢、吵、或者就是不想要）。
        min_gap_minutes: 静多久才算静下来。20 分钟：比一轮对话长，比一顿饭短。
        max_per_day: 一天最多主动开口几次。``None`` = 不限，``0`` = 一次都不来。
        quiet_from / quiet_to: 免打扰时段的起止（本地小时数）。默认 23 → 8。
            **两者相等表示这一闸关掉**，不是"全天静默"。
        source: 话头从哪来：``"memory"``（最近记忆，默认）或 ``"news"``（联网搜到的
            热点，需要联网开关与 DeepSeek key）。**默认记忆**：不改变已有行为，也
            不需要网络。
        news_query: ``source="news"`` 时搜什么。默认「今天的热点新闻」。
        allow_tools: 主动回合允不允许她**自己先查一眼**（只读工具：时间、天气、记忆）。
            默认开——这是"她自己发现天气变了"的唯一实现方式；关掉就退回"只能凭话头
            说话"。所有工具都是只读的，不会改任何东西。
        weather_city: 她主动关心天气的城市。空串 = 不特别关注；填了之后主动回合会
            把城市写进提示，让她去查。
    """

    enabled: bool = True
    min_gap_minutes: int = 20
    max_per_day: int | None = 3
    quiet_from: int = 23
    quiet_to: int = 8
    source: str = "memory"
    news_query: str = "今天的热点新闻"
    allow_tools: bool = True
    weather_city: str = ""


@dataclass(frozen=True)
class ReminderSettings:
    """提醒设置：**到点那一刻要不要打扰他**，以及**程序没开着的时候怎么办**。

    前两项管的是"提醒响的时候发生什么"，**不改变提醒本身**：关掉任意一个，那条提醒
    照旧被标成响过、托盘照旧弹气泡、对话区照旧留一条——变的只是"是谁说的、有没有把
    他叫过来"。第三项管的是另一种时候：**程序根本没开着**。

    Attributes:
        wake_on_alert: 到点时把窗口叫出来。分寸在 ``main_window._wake_up`` 里：**窗口
            正开着时只闪任务栏、绝不抢焦点**；最小化时恢复；藏在托盘里才真的叫出来。

            **默认开**，与记忆那两组"先不替用户做主"的姿态不同：到点了不出声，这个
            功能就等于不存在。而"叫出来"最坏的结果是把窗口从别的窗口底下翻上来一次，
            用户一眼就能看出是程序干的（它带着那条提醒）。
        speak_on_alert: 到点时由模型生成一句话说出来。

            **默认开，但这是三个"会自己动"的开关里唯一一个该有逃生口的**：它要一次
            本机模型推理——实测 3–15 秒（见 ``main_window.SPEECH_MAX_TOKENS``），模型
            慢、或者说话声吵的时候，用户会想关掉它。**关掉之后提醒照响**：托盘气泡与
            对话区那条系统消息一个字都不变（见 ``main_window._on_reminder_fired`` 里
            那条降级路径）——那正是这个功能可以放心默认开着的理由。
        autostart: 开机时自动运行一次无头入口（``--remind``），把机器关着的那段时间里
            到点的提醒补上。

            **默认关，而且是这三个里唯一一个默认关的。** 它不是"程序内部的一个行为"，
            是**在用户的机器上装一个东西**：往 ``HKCU\\...\\Run`` 写一个值。这种事只能由
            用户显式要求——与工具页那条"可读目录空着 = 没授权过任何地方"同一个姿态：
            不替他做一个他从没做过的授权决定。

            它同时是**唯一一项在源码检出下做不到的设置**（``sys.executable`` 是
            python.exe，写进去等于让登录时开一个没有脚本的 Python），所以设置页那个
            勾选框会按 ``autostart.unavailable_reason()`` 灰掉，而不是勾上之后没反应。
    """

    wake_on_alert: bool = True
    speak_on_alert: bool = True
    autostart: bool = False


class SettingsStore:
    """把 :class:`~axo.ui.theme.Theme` 与四组设置
    （:class:`BackendSettings` / :class:`ToolSettings` / :class:`MemorySettings` /
    :class:`ReminderSettings`）在 ``SettingsBackend`` 上读写成扁平键。

    每一组一对 ``load_*`` / ``save_*``，键前缀见上面那段。**不合成一个大
    ``load()``**：设置窗口按页保存，而"改外观时把工具设置也重写一遍"会让一次失败
    的写入波及它不该碰的键。
    """

    def __init__(self, backend: SettingsBackend, *, security_path: Path | None = None) -> None:
        self._backend = backend
        #: 密码/恢复码 verifier 的权威文件（``<data_root>/security/state.json``）。
        #: ``None`` = 老行为（只读 QSettings），单测与不碰安全设置的入口用。
        #: **生产入口必须传**：QSettings 按 Windows 用户分开，删掉/换用户/搬数据根
        #: 都会让它变空，而数据根里的这份不会。
        self._security_path = security_path

    # ── 外观 ────────────────────────────────────────────────────────────────

    def load(self) -> Theme:
        """读出主题。**任何损坏的字段各自回落，绝不抛。**"""
        preset = self._text(_K_PRESET).strip() or _DEFAULT_PRESET.key
        if preset != CUSTOM_PRESET and preset_by_key(preset) is None:
            # 未知预设：可能是降级回旧版本之后读到了新版本的键。回落默认，
            # 而不是抛——用户没有任何办法从界面里改掉一个读不出来的值。
            preset = _DEFAULT_PRESET.key

        accent = self._text(_K_ACCENT).strip()
        try:
            # 借 Theme 自己的校验来判合法：与其在这里重写一遍十六进制解析，
            # 不如让它抛一次。**选了预设时这一项其实用不上**（预设说了算），
            # 但自定义色就是靠这一句兜住的。空串也会在这里被拦下
            # （``parse_hex("")`` 抛），所以不需要另判一次空。
            Theme(preset=CUSTOM_PRESET, accent=accent)
        except ValueError:
            accent = _DEFAULT_PRESET.accent

        return Theme(
            preset=preset,
            accent=accent,
            mode=clamp_mode(self._text(_K_MODE).strip()),
            wallpaper=self._text(_K_WALLPAPER).strip(),
            wallpaper_visible=clamp_wallpaper_visible(
                self._backend.value(_K_VISIBLE, DEFAULT_THEME.wallpaper_visible)
            ),
            banner_text=self._text(_K_BANNER_TEXT).strip(),
            banner_opacity=clamp_banner_opacity(self._backend.value(_K_BANNER_OPACITY, 0)),
            motion=_as_bool(self._backend.value(_K_MOTION, True), True),
        )

    def save(self, theme: Theme) -> None:
        """写回。**可见度写整数百分比**，不写浮点——见模块注释第 3 条。"""
        self._backend.setValue(_K_PRESET, theme.preset)
        self._backend.setValue(_K_ACCENT, theme.accent)
        self._backend.setValue(_K_MODE, theme.mode)
        self._backend.setValue(_K_WALLPAPER, theme.wallpaper)
        self._backend.setValue(_K_VISIBLE, int(theme.wallpaper_visible))
        self._backend.setValue(_K_BANNER_TEXT, theme.banner_text)
        self._backend.setValue(_K_BANNER_OPACITY, int(theme.banner_opacity))
        self._backend.setValue(_K_MOTION, bool(theme.motion))

    # ── 后端 ────────────────────────────────────────────────────────────────

    def load_backend(self) -> BackendSettings:
        """读出后端设置。

        ``mode`` 那条的兜底交给 :meth:`Theme` 的校验，这里只做三件事：空串换成默认
        host/地址、把可能读回成字符串的 bool 收成真 bool、**把密文解回明文 key**。

        **解密失败一律得到空串，不抛**（换机器、换 Windows 账户、密文被手改都是这一路）。
        那是刻意的降级：正确行为是"当作没配"，让用户重填一个——而 ``load_backend`` 在
        启动路径上，这里抛一次程序就打不开了，用户连重填的界面都进不去。
        """
        provider = self._text(_K_PROVIDER).strip()
        cloud_base_url = self._text(_K_CLOUD_BASE_URL).strip() or DEFAULT_CLOUD_BASE_URL
        preset = self._text(_K_CLOUD_PRESET).strip() or cloud_preset_for_url(cloud_base_url)
        if preset != CLOUD_PRESET_CUSTOM and cloud_preset_by_key(preset) is None:
            preset = cloud_preset_for_url(cloud_base_url)
        return BackendSettings(
            provider=provider if provider in _PROVIDERS else PROVIDER_OLLAMA,
            host=self._text(_K_BACKEND_HOST).strip() or DEFAULT_HOST,
            allow_remote=_as_bool(self._backend.value(_K_ALLOW_REMOTE, False)),
            cloud_base_url=cloud_base_url,
            cloud_preset=preset,
            api_key=unprotect(self._text(_K_API_KEY)),
            local_model_path=self._text(_K_LOCAL_MODEL).strip(),
            local_context=max(
                512,
                _as_int(
                    self._backend.value(_K_LOCAL_CONTEXT, DEFAULT_LOCAL_CONTEXT),
                    DEFAULT_LOCAL_CONTEXT,
                ),
            ),
        )

    def save_backend(self, settings: BackendSettings) -> None:
        self._backend.setValue(_K_PROVIDER, settings.provider)
        self._backend.setValue(_K_BACKEND_HOST, settings.host)
        # **存真 bool**，读的时候仍然按 :func:`_as_bool` 收一遍：Qt 在 Windows 上
        # 存得住 bool，但别的平台/别的版本不一定，读取侧不该依赖写入侧的类型。
        self._backend.setValue(_K_ALLOW_REMOTE, bool(settings.allow_remote))
        self._backend.setValue(_K_CLOUD_BASE_URL, settings.cloud_base_url)
        self._backend.setValue(_K_CLOUD_PRESET, settings.cloud_preset)
        # **key 加密后再落盘。** 空串原样存空串（``protect`` 自己会短路），于是
        # "没配 key"与"配了又清掉"在盘上是同一个状态——这正是我们想要的。
        self._backend.setValue(_K_API_KEY, protect(settings.api_key))
        self._backend.setValue(_K_LOCAL_MODEL, settings.local_model_path)
        self._backend.setValue(_K_LOCAL_CONTEXT, int(settings.local_context))

    # ── 工具 ────────────────────────────────────────────────────────────────

    def load_tools(self) -> ToolSettings:
        """读出工具设置。

        **只收绝对路径。** 相对路径的含义取决于**进程的工作目录**，而 GUI 程序的
        工作目录不是用户以为的那个（双击图标启动时它是快捷方式的"起始位置"）。
        一个存成 ``notes`` 的可读目录会在某次启动后指向别的地方——而那是一次
        **静默的授权变更**。所以这类条目直接丢掉，与 :func:`wallpaper_file` 把
        ``../secret.jpg`` 削成 basename 是同一种防御：设置可以被手改，读的一侧
        不能假设它一定是自己写的那种形状。

        （正常路径上不会出现相对路径：唯一的写入口是设置窗口的目录选择框，它给的
        永远是绝对路径。）

        "绝对"判的是**任一平台的口味**，不是当前这台机器的口味——理由见
        :func:`_is_absolute_anywhere`：条目是字符串，它可能是在另一台机器上写的。
        """
        return ToolSettings(
            read_roots=_as_path_list(self._backend.value(_K_READ_ROOTS, [])),
            write_roots=_as_path_list(self._backend.value(_K_WRITE_ROOTS, [])),
            allow_commands=_as_bool(self._backend.value(_K_ALLOW_COMMANDS, False)),
            weather_enabled=_as_bool(self._backend.value(_K_WEATHER_ENABLED, True), True),
            web_enabled=_as_bool(self._backend.value(_K_WEB_ENABLED, False)),
            web_require_approval=_as_bool(self._backend.value(_K_WEB_REQUIRE_APPROVAL, False)),
            cloud_vision=_as_bool(self._backend.value(_K_CLOUD_VISION, False)),
            audio_in=_as_bool(self._backend.value(_K_AUDIO_IN, False)),
            routing_mode=_as_routing_mode(self._backend.value(_K_ROUTING_MODE, ROUTING_AUTO)),
        )

    def save_tools(self, settings: ToolSettings) -> None:
        """写回。**写字符串列表**——``QSettings`` 存得住列表，但读回来的形状要看
        平台（见 :func:`_as_path_list`），所以读取侧不依赖写入侧。"""
        self._backend.setValue(_K_READ_ROOTS, [str(root) for root in settings.read_roots])
        self._backend.setValue(_K_WRITE_ROOTS, [str(root) for root in settings.write_roots])
        self._backend.setValue(_K_ALLOW_COMMANDS, settings.allow_commands)
        self._backend.setValue(_K_WEATHER_ENABLED, settings.weather_enabled)
        self._backend.setValue(_K_WEB_ENABLED, settings.web_enabled)
        self._backend.setValue(_K_WEB_REQUIRE_APPROVAL, settings.web_require_approval)
        self._backend.setValue(_K_CLOUD_VISION, settings.cloud_vision)
        self._backend.setValue(_K_AUDIO_IN, settings.audio_in)
        self._backend.setValue(_K_ROUTING_MODE, _as_routing_mode(settings.routing_mode))

    # ── 表达层（实验） ──────────────────────────────────────────────────────

    def load_expression(self) -> ExpressionSettings:
        return ExpressionSettings(
            enabled=_as_bool(self._backend.value(_K_EXPRESSION_ENABLED, False)),
            model=self._text(_K_EXPRESSION_MODEL),
            templates=_as_bool(self._backend.value(_K_EXPRESSION_TEMPLATES, False)),
        )

    def save_expression(self, settings: ExpressionSettings) -> None:
        self._backend.setValue(_K_EXPRESSION_ENABLED, settings.enabled)
        self._backend.setValue(_K_EXPRESSION_MODEL, settings.model)
        self._backend.setValue(_K_EXPRESSION_TEMPLATES, settings.templates)

    # ── 启动动画 ────────────────────────────────────────────────────────────

    def load_boot(self) -> BootSettings:
        try:
            speed = float(self._backend.value(_K_BOOT_SPEED, 1.0))
        except (TypeError, ValueError):
            speed = 1.0
        theme = str(self._backend.value(_K_BOOT_THEME, "warm") or "warm")
        display = str(self._backend.value(_K_BOOT_DISPLAY, "always") or "always")
        return BootSettings(
            enabled=_as_bool(self._backend.value(_K_BOOT_ENABLED, True), True),
            theme=theme if theme in BOOT_THEMES else "warm",
            speed=min(2.0, max(0.5, speed)),
            require_confirm=_as_bool(self._backend.value(_K_BOOT_CONFIRM, True), True),
            allow_skip=_as_bool(self._backend.value(_K_BOOT_SKIP, True), True),
            sound=_as_bool(self._backend.value(_K_BOOT_SOUND, True), True),
            display=display if display in BOOT_DISPLAY_MODES else "always",
            last_day=self._text(_K_BOOT_LAST_DAY),
        )

    def save_boot(self, settings: BootSettings) -> None:
        self._backend.setValue(_K_BOOT_ENABLED, settings.enabled)
        self._backend.setValue(_K_BOOT_THEME, settings.theme)
        self._backend.setValue(_K_BOOT_SPEED, float(settings.speed))
        self._backend.setValue(_K_BOOT_CONFIRM, settings.require_confirm)
        self._backend.setValue(_K_BOOT_SKIP, settings.allow_skip)
        self._backend.setValue(_K_BOOT_SOUND, settings.sound)
        self._backend.setValue(_K_BOOT_DISPLAY, settings.display)
        self._backend.setValue(_K_BOOT_LAST_DAY, settings.last_day)

    # ── 语音输出（她开口） ──────────────────────────────────────────────────

    def load_voice(self) -> SpeechSettings:
        """读出语音输出设置。bool 走 :func:`_as_bool`（注册表里 ``"false"`` 是真值的
        陷阱，同记忆那两格）；**音量夹回 0–100**——设置可以被手改，读的一侧不假设。"""
        volume = self._backend.value(_K_SPEECH_VOLUME, 80)
        try:
            volume = max(0, min(100, int(volume)))
        except (TypeError, ValueError):
            volume = 80
        base_url = self._text(_K_SPEECH_BASE_URL) or DEFAULT_SPEECH_ENDPOINT
        return SpeechSettings(
            enabled=_as_bool(self._backend.value(_K_SPEECH_ENABLED, True)),
            volume=volume,
            voice=self._text(_K_SPEECH_VOICE),
            bundled=_as_bool(self._backend.value(_K_SPEECH_BUNDLED, True), True),
            base_url=base_url,
            autostart=_as_bool(self._backend.value(_K_SPEECH_AUTOSTART, False), False),
            launch_command=self._text(_K_SPEECH_COMMAND),
            segmented=_as_bool(self._backend.value(_K_SPEECH_SEGMENTED, False), False),
            call_idle_hangup_s=max(
                10, min(3600, _as_int(self._backend.value(_K_SPEECH_CALL_IDLE, 90), 90))
            ),
        )

    def save_voice(self, settings: SpeechSettings) -> None:
        """写回。"""
        self._backend.setValue(_K_SPEECH_ENABLED, settings.enabled)
        self._backend.setValue(_K_SPEECH_VOLUME, settings.volume)
        self._backend.setValue(_K_SPEECH_VOICE, settings.voice)
        self._backend.setValue(_K_SPEECH_BUNDLED, bool(settings.bundled))
        self._backend.setValue(_K_SPEECH_BASE_URL, settings.base_url)
        self._backend.setValue(_K_SPEECH_AUTOSTART, bool(settings.autostart))
        self._backend.setValue(_K_SPEECH_COMMAND, settings.launch_command)
        self._backend.setValue(_K_SPEECH_SEGMENTED, bool(settings.segmented))
        self._backend.setValue(_K_SPEECH_CALL_IDLE, int(settings.call_idle_hangup_s))

    # ── 音乐 ────────────────────────────────────────────────────────────────

    def load_music(self) -> MusicSettings:
        """读出音乐库设置。坏值一律回默认；根目录必须是绝对路径。"""
        root_text = self._text(_K_MUSIC_ROOT).strip()
        root = Path(root_text) if root_text and _is_absolute_anywhere(root_text) else None
        volume = _as_int(self._backend.value(_K_MUSIC_VOLUME, 80), 80)
        return MusicSettings(
            library_root=root,
            scan_on_start=_as_bool(self._backend.value(_K_MUSIC_SCAN_ON_START, True), True),
            online_lyrics=_as_bool(self._backend.value(_K_MUSIC_ONLINE_LYRICS, False), False),
            volume=max(0, min(100, volume)),
        )

    def save_music(self, settings: MusicSettings) -> None:
        self._backend.setValue(
            _K_MUSIC_ROOT, str(settings.library_root) if settings.library_root else ""
        )
        self._backend.setValue(_K_MUSIC_SCAN_ON_START, bool(settings.scan_on_start))
        self._backend.setValue(_K_MUSIC_ONLINE_LYRICS, bool(settings.online_lyrics))
        self._backend.setValue(_K_MUSIC_VOLUME, int(settings.volume))

    # ── 总线 daemon ─────────────────────────────────────────────────────────
    def load_bus(self) -> BusSettings:
        """读总线设置。坏值回默认；间隔夹在 5–3600 秒。"""
        interval = _as_int(self._backend.value(_K_BUS_INTERVAL, 60), 60)
        return BusSettings(
            enabled=_as_bool(self._backend.value(_K_BUS_ENABLED, True), True),
            interval_s=max(5, min(3600, interval)),
        )

    def save_bus(self, settings: BusSettings) -> None:
        self._backend.setValue(_K_BUS_ENABLED, bool(settings.enabled))
        self._backend.setValue(_K_BUS_INTERVAL, int(settings.interval_s))

    # ── 记忆 ────────────────────────────────────────────────────────────────

    def load_memory(self) -> MemorySettings:
        """读出记忆设置。bool 走 :func:`_as_bool`——注册表里读回来的 ``"false"``
        是真值，一个勾选框会自己勾上，而症状是"入库的粒度悄悄换了"。

        **巩固那个开关的默认值是 ``True``，而这里必须写成 ``, True``。** 三处默认
        值（dataclass 的字段默认、这里、设置页的勾选框）少写一处，症状是"新装好的
        程序里那个框没勾上"——而巩固从此一次都不跑，界面上看不出来。
        """
        return MemorySettings(
            task_memory=_as_bool(self._backend.value(_K_TASK_MEMORY, False)),
            propose_enabled=_as_bool(self._backend.value(_K_PROPOSE_ENABLED, False)),
            graph_channel=_as_bool(self._backend.value(_K_GRAPH_CHANNEL, False)),
            rerank_mode=_as_rerank_mode(self._backend.value(_K_RERANK, RERANK_OFF)),
            recall_min_score=min(
                0.9,
                max(
                    0.0,
                    _as_float(
                        self._backend.value(_K_RECALL_MIN_SCORE, DEFAULT_RECALL_MIN_SCORE),
                        DEFAULT_RECALL_MIN_SCORE,
                    ),
                ),
            ),
            consolidation_enabled=_as_bool(
                self._backend.value(_K_CONSOLIDATION_ENABLED, True), True
            ),
            consolidation_interval_s=_as_int(
                self._backend.value(_K_CONSOLIDATION_INTERVAL_S, 86_400), 86_400
            ),
        )

    def save_memory(self, settings: MemorySettings) -> None:
        """写回。存真 bool，读取侧仍然按 :func:`_as_bool` 收一遍（同后端那一节）。"""
        self._backend.setValue(_K_TASK_MEMORY, bool(settings.task_memory))
        self._backend.setValue(_K_PROPOSE_ENABLED, bool(settings.propose_enabled))
        self._backend.setValue(_K_GRAPH_CHANNEL, bool(settings.graph_channel))
        self._backend.setValue(_K_RERANK, settings.rerank_mode)
        self._backend.setValue(_K_RECALL_MIN_SCORE, float(settings.recall_min_score))
        self._backend.setValue(_K_CONSOLIDATION_ENABLED, bool(settings.consolidation_enabled))
        self._backend.setValue(_K_CONSOLIDATION_INTERVAL_S, int(settings.consolidation_interval_s))

    # ── 同步 ────────────────────────────────────────────────────────────────

    def load_sync(self) -> SyncSettings:
        port = _as_int(self._backend.value(_K_SYNC_PORT, 47_831), 47_831)
        devices = _as_int(self._backend.value(_K_SYNC_MAX_DEVICES, 4), 4)
        name = self._backend.value(_K_SYNC_SERVER_NAME, "")
        return SyncSettings(
            enabled=_as_bool(self._backend.value(_K_SYNC_ENABLED, False), False),
            port=max(1024, min(65_535, port)),
            lan_enabled=_as_bool(self._backend.value(_K_SYNC_LAN_ENABLED, True), True),
            lan_cidrs=_as_str_tuple(self._backend.value(_K_SYNC_LAN_CIDRS, [])),
            tailscale_enabled=_as_bool(self._backend.value(_K_SYNC_TAILSCALE, False), False),
            tailscale_same_user_only=_as_bool(
                self._backend.value(_K_SYNC_TAILSCALE_SAME_USER, True), True
            ),
            max_devices=max(1, min(16, devices)),
            server_name=str(name or "").strip()[:64],
        )

    def load_security(self) -> SecuritySettings:
        timeout = _as_int(self._backend.value(_K_SECURITY_IDLE, 900), 900)
        timeout = max(60, min(86_400, timeout))
        stored = SecuritySettings(
            auto_lock_enabled=_as_bool(self._backend.value(_K_SECURITY_AUTO_LOCK, True), True),
            idle_timeout_s=timeout,
            password_verifier=str(self._backend.value(_K_SECURITY_PASSWORD, "") or ""),
            recovery_verifier=str(self._backend.value(_K_SECURITY_RECOVERY, "") or ""),
        )
        if self._security_path is None:
            return stored
        try:
            state = security_state.load_state(self._security_path)
        except security_state.SecurityStateError:
            # 文件在但坏了：只看策略字段没有意义，闸门会按 storage=="corrupt" 失败关闭。
            return replace(stored, password_verifier="", recovery_verifier="", storage="corrupt")
        if state is not None:
            # **文件说了算。** QSettings 只是镜像：它可能被删、属于另一个 Windows
            # 用户、或者停留在一次崩溃前的旧值。
            return replace(
                stored,
                password_verifier=state.password_verifier,
                recovery_verifier=state.recovery_verifier,
            )
        if stored.password_verifier and password_record_ok(stored.password_verifier):
            # 旧版本只有 QSettings：第一次运行时把记录迁到数据根。写失败不拦启动
            # （只读数据目录不该让人进不去），下次启动再试。
            with contextlib.suppress(OSError):
                security_state.save_state(
                    self._security_path,
                    password_verifier=stored.password_verifier,
                    # 恢复码记录坏了就不迁进去：状态文件对格式是严格的，迁一条坏
                    # 记录等于把整个文件变成"损坏"，下次启动直接失败关闭。
                    recovery_verifier=(
                        stored.recovery_verifier
                        if password_record_ok(stored.recovery_verifier)
                        else ""
                    ),
                )
        return stored

    def save_security(self, settings: SecuritySettings) -> None:
        if self._security_path is not None:
            # **先写权威文件，再写镜像。** 崩在两步之间时，下次启动读到的是新
            # 密码，而不是"新密码 + 旧恢复码"这种半套状态。
            security_state.save_state(
                self._security_path,
                password_verifier=settings.password_verifier,
                recovery_verifier=settings.recovery_verifier,
            )
        self._backend.setValue(_K_SECURITY_AUTO_LOCK, bool(settings.auto_lock_enabled))
        self._backend.setValue(_K_SECURITY_IDLE, max(60, min(86_400, int(settings.idle_timeout_s))))
        self._backend.setValue(_K_SECURITY_PASSWORD, settings.password_verifier)
        self._backend.setValue(_K_SECURITY_RECOVERY, settings.recovery_verifier)
        sync = getattr(self._backend, "sync", None)
        if callable(sync):
            sync()

    def save_sync(self, settings: SyncSettings) -> None:
        self._backend.setValue(_K_SYNC_ENABLED, bool(settings.enabled))
        self._backend.setValue(_K_SYNC_PORT, int(settings.port))
        self._backend.setValue(_K_SYNC_LAN_ENABLED, bool(settings.lan_enabled))
        self._backend.setValue(_K_SYNC_LAN_CIDRS, list(settings.lan_cidrs))
        self._backend.setValue(_K_SYNC_TAILSCALE, bool(settings.tailscale_enabled))
        self._backend.setValue(_K_SYNC_TAILSCALE_SAME_USER, bool(settings.tailscale_same_user_only))
        self._backend.setValue(_K_SYNC_MAX_DEVICES, int(settings.max_devices))
        self._backend.setValue(_K_SYNC_SERVER_NAME, settings.server_name)

    # ── 提醒 ────────────────────────────────────────────────────────────────

    def load_reminders(self) -> ReminderSettings:
        """读出提醒设置。

        **两个默认值都是 ``True``，而这里必须写成 ``, True``。** 三处默认值（dataclass
        的字段默认、这里、设置页那两个勾选框的初值）少写一处，症状是"新装好的程序里
        那个框没勾上"——而"到点由她开口"从此一次都不跑，界面上一点异常都看不出来
        （同 :meth:`load_memory` 里那句，那一条是被真实踩过才写下来的）。
        """
        return ReminderSettings(
            wake_on_alert=_as_bool(self._backend.value(_K_WAKE_ON_ALERT, True), True),
            speak_on_alert=_as_bool(self._backend.value(_K_SPEAK_ON_ALERT, True), True),
            # **这一位的默认是 ``False``**，所以这里那个 ``, False`` 正是"三处默认值"
            # 里的第二处——写成 ``, True`` 的话，新装好的程序会在**用户没要求过**的
            # 情况下往注册表里写自启（见 :attr:`ReminderSettings.autostart`）。
            autostart=_as_bool(self._backend.value(_K_AUTOSTART, False), False),
        )

    def load_proactive(self) -> ProactiveSettings:
        """读出主动搭话的设置。

        **五个默认值在这里再写一遍**，与 dataclass 的字段默认保持一致（同
        :meth:`load_reminders` 那条注释：三处默认值少写一处，症状是"新装好的程序里
        那个框没勾上"，而界面上看不出来）。
        """
        return ProactiveSettings(
            enabled=_as_bool(self._backend.value(_K_PROACTIVE_ENABLED, True), True),
            min_gap_minutes=_as_int(self._backend.value(_K_PROACTIVE_MIN_GAP, 20), 20),
            max_per_day=_as_optional_int(self._backend.value(_K_PROACTIVE_MAX_PER_DAY, 3), 3),
            quiet_from=_as_int(self._backend.value(_K_PROACTIVE_QUIET_FROM, 23), 23),
            quiet_to=_as_int(self._backend.value(_K_PROACTIVE_QUIET_TO, 8), 8),
            source=(
                "news"
                if str(self._backend.value(_K_PROACTIVE_SOURCE, "memory")).strip() == "news"
                else "memory"
            ),
            news_query=str(self._backend.value(_K_PROACTIVE_NEWS_QUERY, "今天的热点新闻")).strip()
            or "今天的热点新闻",
            allow_tools=_as_bool(self._backend.value(_K_PROACTIVE_ALLOW_TOOLS, True), True),
            weather_city=self._text(_K_PROACTIVE_WEATHER_CITY),
        )

    def save_proactive(self, settings: ProactiveSettings) -> None:
        """写回。``max_per_day`` 为 ``None`` 时写空串——那个空串就是"不限"。"""
        self._backend.setValue(_K_PROACTIVE_ENABLED, bool(settings.enabled))
        self._backend.setValue(_K_PROACTIVE_MIN_GAP, int(settings.min_gap_minutes))
        self._backend.setValue(
            _K_PROACTIVE_MAX_PER_DAY,
            "" if settings.max_per_day is None else int(settings.max_per_day),
        )
        self._backend.setValue(_K_PROACTIVE_QUIET_FROM, int(settings.quiet_from))
        self._backend.setValue(_K_PROACTIVE_QUIET_TO, int(settings.quiet_to))
        self._backend.setValue(_K_PROACTIVE_SOURCE, settings.source)
        self._backend.setValue(_K_PROACTIVE_NEWS_QUERY, settings.news_query)
        self._backend.setValue(_K_PROACTIVE_ALLOW_TOOLS, bool(settings.allow_tools))
        self._backend.setValue(_K_PROACTIVE_WEATHER_CITY, settings.weather_city)

    def save_reminders(self, settings: ReminderSettings) -> None:
        """写回。存真 bool，读取侧仍然按 :func:`_as_bool` 收一遍（同记忆那一节）。"""
        self._backend.setValue(_K_WAKE_ON_ALERT, bool(settings.wake_on_alert))
        self._backend.setValue(_K_SPEAK_ON_ALERT, bool(settings.speak_on_alert))
        self._backend.setValue(_K_AUTOSTART, bool(settings.autostart))

    # ── 这台机器（app/*）────────────────────────────────────────────────────

    def stored_data_root(self) -> str:
        """用户在界面里选的记忆/数据目录；没设过或值不可用就是空串。

        **只收绝对路径**，与 :meth:`load_tools` 同一条理由、同一套判据
        （:func:`_is_absolute_anywhere`）：这个值决定的是"程序去哪儿读写用户的
        全部记忆"，而相对路径的含义取决于进程的工作目录——双击图标启动时它是
        快捷方式的"起始位置"。一次静默的位置变更比"没设"危险得多。

        **坏值当没设过，不抛。** 注册表可以被手改，而这里抛一次程序就打不开了，
        用户连改回来的界面都进不去（同 :meth:`load_backend` 对解密失败的处置）。
        """
        raw = self._text(_K_DATA_ROOT).strip()
        if not raw:
            return ""
        # ``expanduser`` 在判绝对**之前**，且用返回字符串的那个版本——理由与
        # :func:`_as_path_list` 里那段一字不差（``~/Axo` 是用户能写、且有意义的一种）。
        expanded = os.path.expanduser(raw)
        return expanded if _is_absolute_anywhere(expanded) else ""

    def save_data_root(self, root: str | Path | None) -> None:
        """写下位置。``None`` 与空串都存成空串——"恢复默认位置"就是把这一格清掉，
        而不是把默认路径抄一份进来：抄进来的话，将来默认值变了，那一格会继续指着
        旧地方。"""
        self._backend.setValue(_K_DATA_ROOT, "" if root is None else str(root).strip())

    def onboarding_done(self) -> bool:
        """新手引导走完过没有（**「完成」与「跳过」都算**，叉掉窗口不算）。"""
        return _as_bool(self._backend.value(_K_ONBOARDING_DONE, False))

    def mark_onboarding_done(self, done: bool = True) -> None:
        self._backend.setValue(_K_ONBOARDING_DONE, bool(done))

    def _text(self, key: str) -> str:
        """取一个字符串键。非字符串一律当空——注册表里可能存着别的东西。"""
        value = self._backend.value(key, "")
        return value if isinstance(value, str) else ""


def _as_routing_mode(value: object) -> str:
    """读到不认识的值一律回落 ``auto``。

    与 ``provider`` 那条同一个理由：不认识的值意味着设置是在更新的版本里写的。
    两种猜法都是猜错，但"回落自动"是那个**不减少功能**的错法——钉错方向会让另一侧
    的语域整段消失，而自动最多是"没有按你想要的切"。"""
    text = str(value or "").strip().lower()
    return text if text in ROUTING_MODES else ROUTING_AUTO


def _as_rerank_mode(value: object) -> str:
    """未知值一律回落 ``off``。**不猜最接近的档位**：猜错会悄悄改变排序。"""
    text = str(value or "").strip()
    return text if text in RERANK_MODES else RERANK_OFF


def _as_bool(value: object, default: bool = False) -> bool:
    """把读回来的东西收成 bool。

    ``QSettings`` 读一个写进去的 ``True``，在 Windows 注册表上可能是字符串
    ``"true"``。直接 ``bool(value)`` 的话 ``bool("false")`` 是 **True**——一个
    勾选框会自己勾上，而 :func:`_client` 的护栏就悄悄开了。这是本模块里最值得
    单独写一个函数的一件事。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _as_str_tuple(value: object) -> tuple[str, ...]:
    """把读回来的一格收成字符串元组；单元素字符串当一项，不是逐字符。"""
    if isinstance(value, str):
        raw: list[object] = [value]
    elif isinstance(value, (list, tuple)):
        raw = list(value)
    else:
        return ()
    found: list[str] = []
    for item in raw:
        text = str(item).strip()
        if text and text not in found:
            found.append(text)
    return tuple(found[:16])


def _as_int(value: object, default: int) -> int:
    """把读回来的东西收成 int。**收不了就用 ``default``，绝不抛。**

    与 :func:`_as_bool` 同一处病因：``QSettings`` 在 Windows 上读一个写进去的整数，
    拿回来的可能是字符串 ``"86400"``；手改过注册表的人还能写进 ``"一天"``。让它抛的
    话症状是**主窗口构造失败**（这个值在启动路径上被读），而正确答案是拿默认值接着
    跑起来、由设置页把坏值显示出来。

    ``bool`` 要**先**挡掉：它是 ``int`` 的子类，``int(True)`` 是 1——一个被写坏的
    布尔会让周期变成 1 秒，而那个值会被调度器夹到下限，症状从"打不开"变成"偷偷跑得
    很密"，更难查。
    """
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value == value else default  # NaN 不能转
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return default
    return default


def _as_float(value: object, default: float) -> float:
    """把读回来的东西收成 float。**收不了就 ``default``，绝不抛**——理由同
    :func:`_as_int`：这个值在主窗口构造路径上被读，抛出去就是"打不开"。

    ``bool`` 先挡掉（它是 ``int`` 的子类）：一个被写坏的布尔会让门槛变成 0 或 1，
    前者等于不设门槛，后者等于几乎不注入——两种都是静默的。
    """
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        number = float(value)
        return number if number == number else default  # NaN 不能当门槛
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return default
    return default


def _as_optional_int(value: object, default: int | None) -> int | None:
    """把读回来的东西收成"整数或空"。

    **空串就是 None**，而 ``None`` 在这里是一个**合法取值**（``max_per_day`` 的
    "不限"）。与 :func:`_as_int` 分开写，是因为后者会把空串收成 0——于是"不限"变成
    了"一次都不来"，而这一对正是这条设置里最容易搞反的。
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _as_int(value, 0 if default is None else default)


def _is_absolute_anywhere(text: str) -> bool:
    """这段**文字**在任一平台的口味下算绝对路径吗。

    **不能用 ``Path.is_absolute()``**：它的判据是当前平台的口味，而这里判的是一个
    会跟着配置文件走的**字符串**。用户在文件对话框里挑的目录写进 ``QSettings`` 之后，
    形状是**写下它的那台机器**的形状——Windows 上写的 ``C:/notes`` 在 POSIX 口味下
    只是一个叫 ``C:`` 的普通目录，于是被判成相对路径而丢掉；反过来 ``/home/notes``
    在 Windows 口味下没有盘符（``PureWindowsPath("/home/notes").is_absolute()`` 是假）。
    症状是**可读目录安静地少了一条**，而原因（判据是平台口味的）在界面上完全看不出来。

    这条失效是 CI 的 Linux 腿抓出来的：2026-10-10 五个断言同时红，全是这一个原因。

    **参数是字符串，不是 ``Path``，这是故意的。** 中途写过一版收 ``Path`` 再用
    ``str(path)`` 判，那在 Windows 上是错的：``str(Path("/home/notes"))`` 会被规范化成
    ``\\home\\notes``——两种口味下都不是绝对路径，于是 POSIX 形状的条目在本机照样被丢
    掉，而 Linux 上看起来是对的。**归一化会把"写下时的形状"抹掉**，所以判必须判原文。

    代价是两种口味都收下：Linux 上的一份 ``C:/notes`` 会留在列表里。它不会越过沙箱
    ——真正决定"能不能读"的是 :func:`~axo.agent.fs.resolve_within`，它比的
    是解析后的真实路径，一个不存在的目录读不到任何东西。
    """
    return PurePosixPath(text).is_absolute() or PureWindowsPath(text).is_absolute()


def _as_path_list(value: object) -> tuple[Path, ...]:
    """把读回来的一格收成一个有序去重的绝对路径元组。**不抛。**

    这里要挡的是两种"读回来的形状和写的不是一回事"：

    1. **单元素列表可能读成字符串。** ``QSettings`` 上写一个只有一项的列表，某些
       后端读回来就是一个裸 ``str``。照着"列表"去迭代它，得到的是**逐个字符**——
       于是可读目录会变成一堆单字母目录，而那个症状（"读不了文件"）指不到这里。
    2. **元素可能不是字符串。** 手改过的注册表里可以是数字、可以是嵌套列表。

    非绝对路径的条目丢掉，理由见 :meth:`SettingsStore.load_tools`。
    """
    if isinstance(value, (str, Path)):
        raw: list[object] = [value]
    elif isinstance(value, (list, tuple)):
        raw = list(value)
    else:
        return ()

    found: list[Path] = []
    seen: set[str] = set()
    for entry in raw:
        if isinstance(entry, (str, Path)):
            # ``expanduser`` 必须在判绝对**之前**，而且用的是 ``os.path`` 那个**返回
            # 字符串**的版本：``~/notes`` 相对的是家目录（一个稳定的东西，手改注册表
            # 的人写它是有意义的），展开之后它就是绝对路径；被丢掉的是真正取决于工作
            # 目录的那种（``notes``）。走 ``Path.expanduser()`` 会把分隔符一起归一化，
            # 于是"写下时的形状"没了——判绝对正需要那个形状，见
            # :func:`_is_absolute_anywhere`。
            expanded = os.path.expanduser(str(entry).strip())
        else:
            continue
        if not expanded:
            continue
        if not _is_absolute_anywhere(expanded):
            continue
        path = Path(expanded)
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        found.append(path)
    return tuple(found)


def wallpaper_file(name: str) -> Path | None:
    """``Theme.wallpaper`` 里那个文件名对应的**实际存在的**路径；没有则 ``None``。

    存的是文件名（不是完整路径），理由见 :attr:`~axo.ui.theme.Theme.wallpaper`。
    这个函数是唯一把它变成路径的地方——路径不存在时返回 ``None`` 而不是抛，
    因为那是**常态**：用户把数据目录搬走了、图片被删了、U 盘拔了。

    **注意 load() 不会因为这个函数而清掉设置里的名字。** 名字留在设置里是有意的：
    文件过两天又回来了（重新插上盘、把目录搬回来）时，壁纸就自己恢复了。要不要
    说一句"壁纸没找到"是调用方的事——它才知道该往哪儿说。
    """
    if not name:
        return None
    # 只取 basename：设置里的名字若被手改成 "../../something"，这里也不放它出去。
    # 文件是设置窗口自己复制进去的，永远落在壁纸目录的第一层。
    candidate = wallpapers_dir() / Path(name).name
    return candidate if candidate.is_file() else None

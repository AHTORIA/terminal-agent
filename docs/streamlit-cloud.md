# 把 Echo Studio 发布到网页

在浏览器完成以下三步。需要 GitHub 账号，以及一个云端可访问、支持结构化输出与工具调用的 OpenAI 兼容模型服务。

### 1. 创建应用

打开 [Streamlit Community Cloud](https://share.streamlit.io/)，登录并按提示连接 GitHub。在工作区右上角点击 **Create app**，再选 **Yup, I have an app**。

![工作区右上角的 Create app 按钮](https://docs.streamlit.io/images/streamlit-community-cloud/deploy-empty-new-app.png)

### 2. 选中这个项目

点击 **Paste GitHub URL**，粘贴下面这一行。也可以在三个下拉框分别填写 `AHTORIA/terminal-agent`、`main`、`app.py`。

```text
https://github.com/AHTORIA/terminal-agent/blob/main/app.py
```

![仓库、分支及入口文件的位置](https://docs.streamlit.io/images/streamlit-community-cloud/deploy-an-app.png)

### 3. 配好模型，点击发布

点击 **Advanced settings**，Python 选 **3.12**。把下面的配置粘贴到 **Secrets**，替换成自己的模型名和密钥。使用其他兼容服务时，再填写该服务可从公网访问的 API 基址。点 **Save → Deploy**，应用启动后，地址栏的 `.streamlit.app` 链接即可分享。

```toml
OPENAI_MODEL = "你的模型名"
OPENAI_API_KEY = "你的服务密钥"
# OPENAI_BASE_URL = "https://你的服务域名/v1"
```

使用 **DeepSeek 官方平台** 的密钥时，在 Secrets 中填写以下三行，把第一行引号内的文字换成自己的密钥。已部署的应用从右下角 **Manage app → ⋮ → Settings → Secrets** 进入，保存后回到原网址。

```toml
OPENAI_API_KEY = "你的 DeepSeek API 密钥"
OPENAI_MODEL = "deepseek-flash"
OPENAI_BASE_URL = "https://api.deepseek.com"
```

应用使用 DeepSeek 的 JSON Output 生成规划、记忆与审查数据，并按各节点的 Pydantic 契约校验字段。音乐和提醒使用非思考模式下的指定函数调用。[DeepSeek 官方接口说明](https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/)

![Python 版本和 Secrets 配置面板](https://docs.streamlit.io/images/streamlit-community-cloud/deploy-an-app-advanced.png)

打开应用，输入「只回收到」。应看到右侧用户气泡、左侧回复「收到」，以及侧栏 Critic 的分数和通过记录。手机上点左上角箭头展开终端。默认访客的每个浏览器连接有独立 SQLite 记忆，同一连接点击「新对话」保留记忆，刷新会开启新会话。跨设备恢复需要另行配置[账号续聊](account-memory.md)并由用户开启。音乐和提醒沿用 V4 的本地模拟工具。

截图来自 [Streamlit 官方部署指南](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)。密钥只填在部署设置中。[Secrets 官方说明](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

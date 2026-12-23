"""MaiBot 适配器内部子模块包。

拆分目的：将配置、宿主客户端、聊天命令、WebUI 面板动作与主门面解耦，
同时保持 plugin.py 直接持有全部 @Command / @Tool / @API / @HookHandler
装饰器方法，避免影响 maibot_sdk 的类反射注册。
"""

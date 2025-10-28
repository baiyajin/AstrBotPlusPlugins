import asyncio
from pathlib import Path

from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.star import Context, Star, register
from astrbot.api import logger, AstrBotConfig
import astrbot.api.message_components as Comp

from .rag_database import RAGDatabase
from .event_handler import EventHandler
from .dashscope_provider import DashscopeProvider

class AstrBotEmbeddingAdapter:
    """适配器类，将 AstrBot 的嵌入提供商适配为 nene_astra_bot 插件可用的格式"""
    def __init__(self, astrbot_provider):
        self.astrbot_provider = astrbot_provider
        self.id = f"astrbot_embedding_{astrbot_provider.__class__.__name__}"
        # 使用get_dim()方法获取维度，如果没有则使用默认值
        try:
            self.dimension = astrbot_provider.get_dim()
        except (AttributeError, TypeError):
            self.dimension = 1024  # 默认维度
        
        # 获取模型名称
        try:
            self.model_name = getattr(astrbot_provider, 'model', 'unknown')
        except (AttributeError, TypeError):
            self.model_name = 'astrbot_embedding'
    
    @property
    def embedding_dimension(self) -> int:
        return self.dimension
    
    def get_text_embedding(self, text: str) -> list[float]:
        """同步方法：获取文本的 embedding"""
        try:
            # 调用 AstrBot 提供商的异步方法
            import asyncio
            try:
                loop = asyncio.get_running_loop()
                # 如果已经在事件循环中，使用 run_in_executor
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(self._get_embedding_sync, text)
                    return future.result()
            except RuntimeError:
                # 没有运行的事件循环，创建新的
                return asyncio.run(self._get_embedding_async(text))
        except Exception as e:
            logger.error(f"获取文本嵌入失败: {e}")
            raise
    
    def _get_embedding_sync(self, text: str) -> list[float]:
        """同步包装器"""
        import asyncio
        return asyncio.run(self._get_embedding_async(text))
    
    async def _get_embedding_async(self, text: str) -> list[float]:
        """异步获取嵌入"""
        try:
            result = await self.astrbot_provider.get_embedding(text)
            return result
        except Exception as e:
            logger.error(f"异步获取嵌入失败: {e}")
            raise
    
    def get_image_embedding(self, image_path: str) -> list[float]:
        """同步方法：获取图片的 embedding（如果支持）"""
        try:
            # 检查提供商是否支持图片嵌入
            if hasattr(self.astrbot_provider, 'get_image_embedding'):
                import asyncio
                try:
                    loop = asyncio.get_running_loop()
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future = executor.submit(self._get_image_embedding_sync, image_path)
                        return future.result()
                except RuntimeError:
                    # 没有运行的事件循环，创建新的
                    return asyncio.run(self._get_image_embedding_async(image_path))
            else:
                logger.warning("当前嵌入提供商不支持图片嵌入")
                return None
        except Exception as e:
            logger.error(f"获取图片嵌入失败: {e}")
            return None
    
    def _get_image_embedding_sync(self, image_path: str) -> list[float]:
        """同步包装器"""
        import asyncio
        return asyncio.run(self._get_image_embedding_async(image_path))
    
    async def _get_image_embedding_async(self, image_path: str) -> list[float]:
        """异步获取图片嵌入"""
        try:
            result = await self.astrbot_provider.get_image_embedding(image_path)
            return result
        except Exception as e:
            logger.error(f"异步获取图片嵌入失败: {e}")
            return None

@register(
    "astrbot_plugin_nene_bot",
    "sdy_zjx", # 作者名
    "一个基于RAG与大模型的赛博群友",
    "1.0.0",
    "https://github.com/your-repo/astrbot_plugin_rag_collector"
)
class RAGCollectorPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        self.provider = None
        self.context = context
        self.db = None
        self.handler = None
        
        # 延迟初始化提供商，在插件加载时再获取
        asyncio.create_task(self._init_provider())

    async def _init_provider(self):
        """异步初始化提供商"""
        provider = None
        
        # 添加调试信息
        logger.info(f"nene_astra_bot 插件配置: use_astrbot_embedding={self.config.get('use_astrbot_embedding', False)}")
        
        # 检查是否使用 AstrBot 的嵌入提供商
        if self.config.get("use_astrbot_embedding", False):
            try:
                # 使用 AstrBot 的嵌入提供商
                # 直接从context获取provider_manager
                provider_manager = self.context.provider_manager
                if provider_manager:
                    embedding_provider_id = self.config.get("embedding_provider_id", "bge-m3-本地-FlagEmbedding")
                    # 通过inst_map获取嵌入提供商
                    astrbot_provider = provider_manager.inst_map.get(embedding_provider_id)
                    
                    if astrbot_provider and hasattr(astrbot_provider, 'get_embedding'):
                        # 使用适配器包装 AstrBot 提供商
                        provider = AstrBotEmbeddingAdapter(astrbot_provider)
                        logger.info(f"插件 'rag_collector' 成功使用 AstrBot 嵌入提供商: {embedding_provider_id}")
                    else:
                        logger.warning(f"未找到指定的嵌入提供商: {embedding_provider_id}")
                else:
                    logger.warning("未找到 ProviderManager 服务")
            except Exception as e:
                logger.error(f"使用 AstrBot 嵌入提供商失败: {e}")
        
        # 如果 AstrBot 嵌入提供商不可用，尝试使用 Dashscope
        if not provider:
            try:
                # 从插件配置中读取 dashscope 的配置 (现在主要为 model_name)
                ds_config = self.config.get("dashscope_config", {})

                # 创建 DashscopeProvider 实例。
                provider = DashscopeProvider(config=ds_config)

                logger.info(f"插件 'rag_collector' 成功创建 Dashscope 提供商，模型: {provider.model_name}。")

            except Exception as e:
                # 捕获因环境变量未设置或其他原因导致的初始化失败
                logger.error(f"插件 'rag_collector' 创建 Dashscope 提供商失败: {e}")
                logger.error("请确保您已在环境变量中正确设置了 DASHSCOPE_API_KEY。")
        
        self.provider = provider
        
        # 如果提供商可用，初始化数据库
        if self.provider:
            await self._init_database()

    async def _init_database(self):
        """初始化数据库"""
        # 设置文件和数据库路径
        plugin_data_path = Path("data") / "rag_collector_plugin"
        db_path = plugin_data_path / "lancedb"
        image_path = plugin_data_path / "images"

        # 初始化数据库实例
        self.db = RAGDatabase(db_path=db_path, embedding_provider=self.provider)

        # 初始化事件处理器
        self.handler = EventHandler(
            context=self.context,
            config=self.config,
            rag_db=self.db,
            image_save_path=image_path
        )

        # 进行数据库表的初始化
        self.db.init_table()

        logger.info("RAG Collector 插件已加载。")

    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    async def on_group_message_listener(self, event: AstrMessageEvent, **kwargs):
        """
        [注册] 被动监听所有群消息，并交由 handler 的新流程处理。
        """
        # 确保数据库已初始化，如果未初始化则等待
        if not hasattr(self, 'db') or not self.db:
            logger.info("RAG Collector 数据库未初始化，等待初始化完成...")
            # 等待最多5秒
            for _ in range(50):  # 50 * 0.1 = 5秒
                await asyncio.sleep(0.1)
                if hasattr(self, 'db') and self.db:
                    break
            else:
                logger.warning("RAG Collector 数据库初始化超时，跳过消息处理")
                return
            
        async for result in self.handler.handle_new_message(event):
            yield result

    @filter.command("rag_search", alias={'搜索记录', 'rag'})
    async def search_rag_records(self, event: AstrMessageEvent, *, query: str):
        """
        [注册] /rag_search 指令，将请求交由 handler 处理并返回结果。
        """
        async for result in self.handler.process_rag_search_command(event, query):
            yield result

    @filter.command("llm_mute")
    async def llm_mute(self, event: AstrMessageEvent, *, scope: str):
        """
        [注册] /llm_mute 指令，禁用自动回复。
        """
        sender_id = event.get_sender_id()
        admins = self.config.get("admins_id", [])
        is_admin = sender_id in admins

        if not is_admin:
            yield event.chain_result([Comp.Plain("抱歉，只有管理员才能使用此命令。")])
            return

        if not scope:
            yield event.chain_result([Comp.Plain("请输入要禁用的范围 (all / 群号)。")])
            return

        self.handler.mute(scope)
        if scope == 'all':
            yield event.chain_result([Comp.Plain("已全局禁用所有群聊的自动回复功能。")])
        else:
            yield event.chain_result([Comp.Plain(f"已禁用群聊 {scope} 的自动回复功能。")])

    @filter.command("llm_enable")
    async def llm_enable(self, event: AstrMessageEvent, *, scope: str):
        """
        [注册] /llm_enable 指令，启用自动回复。
        """
        sender_id = event.get_sender_id()
        admins = self.config.get("admins_id", [])
        is_admin = sender_id in admins

        if not is_admin:
            yield event.chain_result([Comp.Plain("抱歉，只有管理员才能使用此命令。")])
            return

        if not scope:
            yield event.chain_result([Comp.Plain("请输入要启用的范围 (all / 群号)。")])
            return

        self.handler.unmute(scope)
        if scope == 'all':
            yield event.chain_result([Comp.Plain("已全局启用所有群聊的自动回复功能。")])
        else:
            await event.send(event.plain_result(f"已启用群聊 {scope} 的自动回复功能。"))


    async def terminate(self):
        """
        插件卸载/停用时调用。
        """
        logger.info("RAG Collector 插件已卸载。")
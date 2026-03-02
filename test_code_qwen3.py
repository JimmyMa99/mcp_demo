import asyncio
import json
import base64
from io import BytesIO
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict, field
from datetime import datetime

from openai import OpenAI
from PIL import Image
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import json
import random
import io
import ast
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from PIL import ImageColor
import xml.etree.ElementTree as ET


## MCP 管理器

class MCP_Manager:
    def __init__(self, mcp_server_path: str):
        self.mcp_server_path = mcp_server_path
        self.mcp_session: Optional[ClientSession] = None
        self.stdio_context = None

    async def setup_mcp(self):
        """初始化 MCP 连接"""
        print("正在连接 MCP 服务器...")
        
        server_params = StdioServerParameters(
            command="python",
            args=[self.mcp_server_path],
        )
        
        self.stdio_context = stdio_client(server_params)
        read, write = await self.stdio_context.__aenter__()
        
        self.mcp_session = ClientSession(read, write)
        await self.mcp_session.__aenter__()
        await self.mcp_session.initialize()
        
        tools_result = await self.mcp_session.list_tools()
        print("\n✓ MCP 连接成功！可用工具:")
        for tool in tools_result.tools:
            print(f"  - {tool.name}")
        print()
        
    async def cleanup_mcp(self):
        """清理 MCP 连接"""
        if self.mcp_session:
            await self.mcp_session.__aexit__(None, None, None)
        if self.stdio_context:
            await self.stdio_context.__aexit__(None, None, None)

    async def execute_mcp_code(
        self, 
        code: str, 
        session_id: str,
        initialization_images: Optional[List[str]] = None
    ) -> Dict:
        """执行 MCP 代码"""
        arguments = {
            "session_id": session_id,
            "code": code,
            "timeout": 60
        }
        
        if initialization_images:
            arguments["initialization_images"] = initialization_images
        
        print(f"\n执行 MCP 代码 (session: {session_id})...")
        
        try:
            result = await self.mcp_session.call_tool(
                "execute_python",
                arguments
            )
            
            parsed_result = {
                "status": "success",
                "stdout": "",
                "stderr": "",
                "images": []
            }
            
            for content in result.content:
                if content.type == "text":
                    text = content.text
                    if "**stdout:**" in text:
                        parsed_result["stdout"] = text.split("```")[1].strip() if "```" in text else text
                    elif "**stderr:**" in text:
                        parsed_result["stderr"] = text.split("```")[1].strip() if "```" in text else text
                    elif "**Error**" in text:
                        parsed_result["status"] = "error"
                        parsed_result["error"] = text
                elif content.type == "image":
                    parsed_result["images"].append(content.data)
            
            print(f"✓ 执行成功 (输出: {len(parsed_result['stdout'])} 字符, 图片: {len(parsed_result['images'])} 张)")
            return parsed_result
            
        except Exception as e:
            print(f"✗ 执行失败: {e}")
            import traceback
            traceback.print_exc()
            return {
                "status": "error",
                "error": str(e),
                "stdout": "",
                "stderr": str(e),
                "images": []
            }


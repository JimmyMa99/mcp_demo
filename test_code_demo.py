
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


@dataclass
class ConversationTurn:
    """单轮对话记录"""
    timestamp: str
    stage: str
    role: str  # 'user' or 'assistant'
    content: str
    image_included: bool = False
    

@dataclass
class PersonDetection:
    """人物检测结果"""
    person_id: int
    bbox_2d: List[int]  # [x1, y1, x2, y2]
    confidence: str
    description: str
    interest_score: float = 0.0


@dataclass
class PersonAnalysis:
    """人物详细分析"""
    person_id: int
    original_bbox: List[int]
    cropped_image_base64: str
    detailed_description: str
    attributes: Dict[str, Any]


class PeopleDetectionPipeline:
    """人物检测流水线：让模型自主生成代码完成任务"""
    
    def __init__(
        self, 
        api_key: str,
        mcp_server_path: str = "./code_interpreter_mcp.py",
        base_url: str = "https://api.siliconflow.cn/v1"
    ):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = "Qwen/Qwen3-VL-30B-A3B-Instruct"
        self.mcp_server_path = mcp_server_path
        self.mcp_session = None
        self.stdio_context = None
        
        # 保存所有结果
        self.all_people: List[PersonDetection] = []
        self.selected_person: Optional[PersonDetection] = None
        self.person_analysis: Optional[PersonAnalysis] = None
        
        # 对话历史
        self.conversation_history: List[ConversationTurn] = []
        
        # 可视化图片
        self.visualization_images: List[str] = []
        
    def add_conversation(self, stage: str, role: str, content: str, has_image: bool = False):
        """添加对话记录"""
        self.conversation_history.append(ConversationTurn(
            timestamp=datetime.now().isoformat(),
            stage=stage,
            role=role,
            content=content,
            image_included=has_image
        ))
        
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
        
    def image_to_base64(self, image_path: str) -> str:
        """将图片转换为 base64"""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    
    def call_vision_api(self, image_data: str, prompt: str, is_base64: bool = False) -> str:
        """调用视觉 API"""
        if is_base64:
            image_url = f"data:image/png;base64,{image_data}"
        else:
            image_url = f"data:image/png;base64,{self.image_to_base64(image_data)}"
        
        # 记录用户提示
        self.add_conversation(
            stage="api_call",
            role="user",
            content=prompt,
            has_image=True
        )
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
        )
        
        answer = response.choices[0].message.content
        
        # 记录助手回答
        self.add_conversation(
            stage="api_call",
            role="assistant",
            content=answer,
            has_image=False
        )
        
        return answer
    
    def parse_people_json(self, text: str) -> List[PersonDetection]:
        """解析人物检测 JSON"""
        text = text.replace('```json', '').replace('```', '').strip()
        try:
            data = json.loads(text)
            if not isinstance(data, list):
                data = [data]
            
            people = []
            for i, item in enumerate(data):
                people.append(PersonDetection(
                    person_id=i + 1,
                    bbox_2d=item.get("bbox_2d", [0, 0, 1000, 1000]),
                    confidence=item.get("confidence", "unknown"),
                    description=item.get("description", "person"),
                    interest_score=0.0
                ))
            return people
            
        except json.JSONDecodeError as e:
            print(f"JSON 解析失败: {e}")
            print(f"原始文本: {text[:500]}")
            return []
    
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
    
    async def ask_model_to_generate_code(self, task_description: str, context_info: Dict = None) -> str:
        """让模型生成代码来完成任务"""
        prompt = f"""You are a Python expert. Please write complete Python code to accomplish this task:

{task_description}

Context information:
{json.dumps(context_info, indent=2) if context_info else 'None'}

Requirements:
1. Write COMPLETE, EXECUTABLE Python code
2. Use PIL, matplotlib, or other standard libraries as needed
3. The code will be executed in an environment where matplotlib figures will be automatically captured
4. Include all necessary imports
5. Add comments to explain your approach
6. Print useful debugging information
7. Handle errors gracefully

Return ONLY the Python code in a ```python code block, nothing else."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}]
        )
        
        answer = response.choices[0].message.content
        
        # 提取代码块
        if "```python" in answer:
            code = answer.split("```python")[1].split("```")[0].strip()
        elif "```" in answer:
            code = answer.split("```")[1].split("```")[0].strip()
        else:
            code = answer.strip()
        
        return code
    
    async def stage1_detect_all_people(self, image_path: str) -> List[PersonDetection]:
        """阶段1：检测图片中所有人物"""
        print("=" * 60)
        print("Stage 1: 检测所有人物")
        print("=" * 60)
        
        prompt = """Please detect ALL people in this image, no matter how small or partially visible they are.

For each person detected, provide:
1. bbox_2d: normalized coordinates [x1, y1, x2, y2] in range 0-1000
2. confidence: "high", "medium", or "low" based on visibility
3. description: brief description (e.g., "woman in red dress", "man with hat")

Return in JSON array format:
```json
[
    {
        "bbox_2d": [x1, y1, x2, y2],
        "confidence": "high/medium/low",
        "description": "brief description"
    }
]
```

Be thorough - detect everyone visible, including people in the background."""
        
        response = self.call_vision_api(image_path, prompt)
        print(f"\n人物检测响应:\n{response}\n")
        
        people = self.parse_people_json(response)
        self.all_people = people
        
        print(f"\n检测到 {len(people)} 个人物:")
        for person in people:
            print(f"  #{person.person_id}: {person.description} (置信度: {person.confidence})")
        
        return people
    
    async def stage2_select_most_interesting(self, image_path: str) -> PersonDetection:
        """阶段2：选择最感兴趣的人物"""
        print("\n" + "=" * 60)
        print("Stage 2: 选择最感兴趣的人物")
        print("=" * 60)
        
        if not self.all_people:
            print("没有检测到人物")
            return None
        
        # 构建人物列表描述
        people_list = "\n".join([
            f"Person #{p.person_id}: {p.description} at bbox {p.bbox_2d}"
            for p in self.all_people
        ])
        
        prompt = f"""I detected {len(self.all_people)} people in this image:

{people_list}

Please analyze the image and tell me which person is the MOST INTERESTING or PROMINENT in this scene. Consider factors like:
- Position in the frame (center vs edge)
- Size and visibility
- What they're doing
- Visual prominence
- Context and relevance to the scene

Respond with:
1. The person_id (number) of the most interesting person
2. A brief explanation of why this person is most interesting
3. An interest score from 0-10

Format:
```json
{{
    "selected_person_id": <number>,
    "reason": "<explanation>",
    "interest_score": <0-10>
}}
```"""
        
        response = self.call_vision_api(image_path, prompt)
        print(f"\n选择响应:\n{response}\n")
        
        # 解析选择结果
        try:
            text = response.replace('```json', '').replace('```', '').strip()
            selection = json.loads(text)
            
            selected_id = selection.get("selected_person_id", 1)
            reason = selection.get("reason", "Most prominent person")
            interest_score = selection.get("interest_score", 5.0)
            
            # 找到对应的人物
            self.selected_person = next(
                (p for p in self.all_people if p.person_id == selected_id),
                self.all_people[0]  # fallback to first person
            )
            self.selected_person.interest_score = interest_score
            
            print(f"✓ 选择了 #{self.selected_person.person_id}: {self.selected_person.description}")
            print(f"  原因: {reason}")
            print(f"  兴趣分数: {interest_score}/10")
            
        except Exception as e:
            print(f"解析失败，默认选择第一个人物: {e}")
            self.selected_person = self.all_people[0]
            self.selected_person.interest_score = 5.0
        
        return self.selected_person
    
    async def stage3_crop_and_zoom(self, original_image_path: str) -> str:
        """阶段3：让模型生成代码来裁剪放大选中的人物"""
        print("\n" + "=" * 60)
        print("Stage 3: 裁剪放大选中的人物 (模型自主生成代码)")
        print("=" * 60)
        
        if not self.selected_person:
            print("没有选中的人物")
            return None
        
        # 读取图片尺寸
        with Image.open(original_image_path) as img:
            width, height = img.size
        
        original_base64 = self.image_to_base64(original_image_path)
        
        # 让模型生成裁剪代码
        task_description = f"""
Task: Crop and zoom in on a person from an image.

The image is available as 'image_0' (PIL Image object) - it has already been loaded for you.
Original image size: {width} x {height} pixels

Person information:
- Person ID: {self.selected_person.person_id}
- Description: {self.selected_person.description}
- Bounding box (normalized 0-1000): {self.selected_person.bbox_2d}

Your task:
1. Convert the normalized bounding box coordinates to absolute pixel coordinates
2. Add some padding (e.g., 20-30%) around the person to include context
3. Crop the image to this region
4. Display the cropped image using matplotlib
5. Print information about the crop (size, coordinates, etc.)

Important:
- The image is already loaded as 'image_0', don't load it again
- Use matplotlib.pyplot.show() to display the result
- Make sure coordinates are valid (within image bounds)
"""
        
        context_info = {
            "image_size": [width, height],
            "person_id": self.selected_person.person_id,
            "normalized_bbox": self.selected_person.bbox_2d,
            "description": self.selected_person.description
        }
        
        print("\n📝 让模型生成裁剪代码...")
        generated_code = await self.ask_model_to_generate_code(task_description, context_info)
        
        print("\n生成的代码:")
        print("-" * 60)
        print(generated_code)
        print("-" * 60)
        
        # 执行生成的代码
        session_id = f"crop_person_{self.selected_person.person_id}_{int(datetime.now().timestamp())}"
        result = await self.execute_mcp_code(
            generated_code,
            session_id,
            initialization_images=[original_base64]
        )
        
        if result["status"] == "success" and result["images"]:
            cropped_base64 = result["images"][0]
            print(f"✓ 人物裁剪成功")
            return cropped_base64
        else:
            print(f"✗ 裁剪失败")
            print(f"  stdout: {result.get('stdout', '')[:200]}")
            print(f"  stderr: {result.get('stderr', '')[:200]}")
            return None
    
    async def stage4_detailed_description(self, cropped_image_base64: str):
        """阶段4：详细描述选中的人物"""
        print("\n" + "=" * 60)
        print("Stage 4: 详细描述人物")
        print("=" * 60)
        
        prompt = """Please provide a VERY DETAILED description of this person. Include:

1. **Physical Appearance:**
   - Gender and approximate age
   - Facial features (if visible)
   - Hair style and color
   - Build and posture

2. **Clothing and Accessories:**
   - Detailed description of clothing items
   - Colors and patterns
   - Accessories (jewelry, bags, glasses, etc.)

3. **Activity and Context:**
   - What is the person doing?
   - Their expression and body language
   - Relationship to surroundings

4. **Notable Characteristics:**
   - Any distinctive features
   - Overall impression

Please be thorough and observant. Provide rich, vivid details.

Also provide structured attributes in JSON format at the end:
```json
{
    "gender": "male/female/unknown",
    "age_range": "child/teen/young_adult/middle_aged/senior",
    "clothing_colors": ["color1", "color2"],
    "activity": "description",
    "notable_features": ["feature1", "feature2"]
}
```"""
        
        response = self.call_vision_api(cropped_image_base64, prompt, is_base64=True)
        print(f"\n详细描述:\n{response}\n")
        
        # 尝试提取 JSON 属性
        attributes = {}
        try:
            json_start = response.rfind('```json')
            if json_start != -1:
                json_text = response[json_start:].replace('```json', '').replace('```', '').strip()
                attributes = json.loads(json_text)
        except:
            pass
        
        # 保存分析结果
        self.person_analysis = PersonAnalysis(
            person_id=self.selected_person.person_id,
            original_bbox=self.selected_person.bbox_2d,
            cropped_image_base64=cropped_image_base64,
            detailed_description=response,
            attributes=attributes
        )
        
        return response
    
    async def stage5_visualize_all(self, original_image_path: str):
        """阶段5：让模型生成代码来可视化所有检测到的人物"""
        print("\n" + "=" * 60)
        print("Stage 5: 可视化所有检测结果 (模型自主生成代码)")
        print("=" * 60)
        
        if not self.all_people:
            print("没有人物可视化")
            return
        
        original_base64 = self.image_to_base64(original_image_path)
        
        # 读取图片尺寸
        with Image.open(original_image_path) as img:
            width, height = img.size
        
        # 准备人物数据
        people_data = [
            {
                "person_id": p.person_id,
                "bbox_2d": p.bbox_2d,
                "description": p.description,
                "confidence": p.confidence,
                "is_selected": p.person_id == (self.selected_person.person_id if self.selected_person else -1)
            }
            for p in self.all_people
        ]
        
        task_description = f"""
Task: Visualize all detected people in an image with bounding boxes.

The image is available as 'image_0' (PIL Image object) - already loaded.
Image size: {width} x {height} pixels

People to visualize: {json.dumps(people_data, indent=2)}

Your task:
1. Draw bounding boxes around each person
2. Use different colors for selected vs non-selected people (e.g., red for selected, green for others)
3. Make the selected person's box thicker/more prominent
4. Add labels showing person ID and description
5. Add a visual indicator (like ⭐) for the selected person
6. Display the final result using matplotlib

Important:
- Convert normalized coordinates (0-1000) to pixel coordinates
- The image is already loaded as 'image_0'
- Use PIL's ImageDraw for drawing
- Display with matplotlib.pyplot.show()
- Print summary information
"""
        
        context_info = {
            "image_size": [width, height],
            "people": people_data,
            "selected_person_id": self.selected_person.person_id if self.selected_person else None
        }
        
        print("\n📝 让模型生成可视化代码...")
        generated_code = await self.ask_model_to_generate_code(task_description, context_info)
        
        print("\n生成的代码:")
        print("-" * 60)
        print(generated_code)
        print("-" * 60)
        
        session_id = f"visualize_{int(datetime.now().timestamp())}"
        result = await self.execute_mcp_code(
            generated_code,
            session_id,
            initialization_images=[original_base64]
        )
        
        if result["images"]:
            self.visualization_images.extend(result["images"])
            print(f"✓ 可视化完成，生成了 {len(result['images'])} 张图片")
        else:
            print("✗ 可视化失败")
            if result.get("stderr"):
                print(f"  错误信息: {result['stderr']}")
    
    def save_all_results(self, output_dir: str = "./people_detection_results"):
        """保存所有结果"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. 保存完整的对话历史
        conversation_file = output_path / f"conversation_history_{timestamp}.json"
        with open(conversation_file, "w", encoding="utf-8") as f:
            json.dump({
                "total_turns": len(self.conversation_history),
                "conversation": [asdict(turn) for turn in self.conversation_history]
            }, f, indent=2, ensure_ascii=False)
        
        print(f"\n保存结果:")
        print(f"  - 对话历史 ({len(self.conversation_history)} 轮): {conversation_file}")
        
        # 2. 保存检测结果摘要
        summary = {
            "timestamp": timestamp,
            "total_people_detected": len(self.all_people),
            "all_people": [
                {
                    "person_id": p.person_id,
                    "bbox_2d": p.bbox_2d,
                    "confidence": p.confidence,
                    "description": p.description,
                    "interest_score": p.interest_score
                }
                for p in self.all_people
            ],
            "selected_person": {
                "person_id": self.selected_person.person_id,
                "description": self.selected_person.description,
                "interest_score": self.selected_person.interest_score
            } if self.selected_person else None,
            "detailed_analysis": {
                "description": self.person_analysis.detailed_description,
                "attributes": self.person_analysis.attributes
            } if self.person_analysis else None
        }
        
        summary_file = output_path / f"detection_summary_{timestamp}.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"  - 检测摘要: {summary_file}")
        
        # 3. 保存可视化图片
        for i, img_base64 in enumerate(self.visualization_images):
            img_data = base64.b64decode(img_base64)
            img_file = output_path / f"visualization_all_people_{timestamp}.png"
            with open(img_file, "wb") as f:
                f.write(img_data)
            print(f"  - 可视化图片: {img_file}")
        
        # 4. 保存选中人物的裁剪图
        if self.person_analysis:
            img_data = base64.b64decode(self.person_analysis.cropped_image_base64)
            img_file = output_path / f"selected_person_{self.selected_person.person_id}_{timestamp}.png"
            with open(img_file, "wb") as f:
                f.write(img_data)
            print(f"  - 选中人物裁剪图: {img_file}")
        
        # 5. 生成可读的文本报告
        report_file = output_path / f"analysis_report_{timestamp}.txt"
        with open(report_file, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("人物检测分析报告\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"分析时间: {timestamp}\n")
            f.write(f"检测到的人物总数: {len(self.all_people)}\n\n")
            
            f.write("所有检测到的人物:\n")
            f.write("-" * 80 + "\n")
            for p in self.all_people:
                marker = " ⭐ [SELECTED]" if p == self.selected_person else ""
                f.write(f"#{p.person_id}{marker}\n")
                f.write(f"  描述: {p.description}\n")
                f.write(f"  位置: {p.bbox_2d}\n")
                f.write(f"  置信度: {p.confidence}\n")
                if p.interest_score > 0:
                    f.write(f"  兴趣分数: {p.interest_score}/10\n")
                f.write("\n")
            
            if self.person_analysis:
                f.write("\n" + "=" * 80 + "\n")
                f.write("选中人物的详细分析\n")
                f.write("=" * 80 + "\n\n")
                f.write(self.person_analysis.detailed_description)
                f.write("\n\n")
                
                if self.person_analysis.attributes:
                    f.write("结构化属性:\n")
                    f.write(json.dumps(self.person_analysis.attributes, indent=2, ensure_ascii=False))
                    f.write("\n")
        
        print(f"  - 文本报告: {report_file}")
        
        print(f"\n所有结果已保存到: {output_path}")
    
    async def run_full_pipeline(self, image_path: str):
        """运行完整流水线"""
        print(f"\n{'='*80}")
        print(f"人物检测分析流水线 (模型自主生成代码版本)")
        print(f"图片: {image_path}")
        print(f"{'='*80}\n")
        
        try:
            # 初始化 MCP
            await self.setup_mcp()
            
            # Stage 1: 检测所有人物
            people = await self.stage1_detect_all_people(image_path)
            
            if not people:
                print("未检测到任何人物，流程结束")
                return
            
            # Stage 2: 选择最感兴趣的人物
            selected = await self.stage2_select_most_interesting(image_path)
            
            if not selected:
                print("未能选择人物，流程结束")
                return
            
            # Stage 3: 模型生成代码裁剪放大
            cropped_base64 = await self.stage3_crop_and_zoom(image_path)
            
            if not cropped_base64:
                print("裁剪失败，流程结束")
                return
            
            # Stage 4: 详细描述
            await self.stage4_detailed_description(cropped_base64)
            
            # Stage 5: 模型生成代码可视化所有人物
            await self.stage5_visualize_all(image_path)
            
            # 保存所有结果
            self.save_all_results()
            
            print("\n" + "="*80)
            print("流水线执行完成！")
            print("="*80)
            
            # 打印摘要
            print(f"\n检测摘要:")
            print(f"  - 总共检测到 {len(self.all_people)} 个人物")
            print(f"  - 选中了 #{self.selected_person.person_id}: {self.selected_person.description}")
            print(f"  - 兴趣分数: {self.selected_person.interest_score}/10")
            print(f"  - 对话轮数: {len(self.conversation_history)}")
            
        finally:
            # 清理 MCP 连接
            await self.cleanup_mcp()


async def main():
    pipeline = PeopleDetectionPipeline(
        api_key="YOUR_API_KEY",
        mcp_server_path="./code_interpreter_mcp.py"
    )
    
    await pipeline.run_full_pipeline("/home/mzm/code/mcp_proj/source/demo.jpg")


if __name__ == "__main__":
    asyncio.run(main())

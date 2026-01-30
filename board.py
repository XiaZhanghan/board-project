import cv2
import mediapipe as mp
import numpy as np
import time
import os
from enum import Enum
from PIL import Image, ImageDraw, ImageFont

# ==================== 中文文本渲染器 ====================
class ChineseTextRenderer:
    """使用Pillow渲染中文文本到OpenCV图像"""
    def __init__(self, font_size=20):
        self.font_size = font_size
        self.font_path = None
        self.font = None
        self.load_chinese_font()

    def load_chinese_font(self):
        """加载系统中文字体"""
        font_paths = []
        if os.name == 'nt':
            font_paths = [
                "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                "C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/msjh.ttc"
            ]
        elif os.name == 'posix' and os.uname().sysname == 'Darwin':
            font_paths = [
                "/System/Library/Fonts/PingFang.ttc",
                "/System/Library/Fonts/Hiragino Sans GB.ttc",
                "/System/Library/Fonts/STHeiti Light.ttc"
            ]
        else:
            font_paths = [
                "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/arphic/uming.ttc"
            ]
        for font_path in font_paths:
            if os.path.exists(font_path):
                try:
                    self.font = ImageFont.truetype(font_path, self.font_size)
                    self.font_path = font_path
                    print("成功加载中文字体: " + os.path.basename(font_path))
                    return
                except Exception as e:
                    continue
        print("警告：未找到系统中文字体，将使用默认字体（可能显示乱码）")
        self.font = ImageFont.load_default()

    def put_text(self, cv_img, text, position, font_size=None, color=(255, 255, 255)):
        """在OpenCV图像上绘制文本（支持中文）"""
        font_size = font_size or self.font_size
        pil_color = (color[2], color[1], color[0])
        pil_img = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        try:
            font = ImageFont.truetype(self.font_path, font_size) if self.font_path else ImageFont.load_default()
        except:
            font = ImageFont.load_default()
        draw.text(position, text, font=font, fill=pil_color)
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# ==================== 枚举定义 ====================
class DrawingMode(Enum):
    """绘画模式枚举"""
    DRAW = 1      # 绘画模式
    ERASE = 2     # 擦除模式

class BrushColor(Enum):
    """画笔颜色枚举"""
    RED = (0, 0, 255)
    GREEN = (0, 255, 0)
    BLUE = (255, 0, 0)
    YELLOW = (0, 255, 255)
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)

# ==================== 主类定义 ====================
class AirPaintBoard:
    """空中绘画板主类（张嘴切色+移除笔刷+无特殊符号版）"""
    def __init__(self):
        """初始化绘画板"""
        self.text_renderer = ChineseTextRenderer(font_size=20)
        # 初始化摄像头
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("错误：无法打开摄像头！")
            exit(1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # MediaPipe 手部检测
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False, max_num_hands=1,
            min_detection_confidence=0.7, min_tracking_confidence=0.7
        )
        # MediaPipe 面部网格（用于张嘴检测）
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1,
            min_detection_confidence=0.7, min_tracking_confidence=0.7,
            refine_landmarks=True  # 精细化关键点，提升嘴部检测精度
        )

        # 绘画相关变量（固定笔刷）
        self.canvas = None
        self.last_point = None
        self.current_color = BrushColor.RED.value
        self.brush_fixed_size = 10  # 固定笔刷大小
        self.mode = DrawingMode.DRAW
        # 手势状态
        self.is_drawing = False
        self.is_erasing = False

        # 颜色相关
        self.colors = [c.value for c in BrushColor]
        self.color_names = ["红色", "绿色", "蓝色", "黄色", "白色", "黑色"]

        # 张嘴检测核心配置
        self.last_open_mouth_time = 0  # 张嘴防抖动时间戳
        self.mouth_cooldown = 1.5      # 张嘴切色冷却时间1.5秒
        self.mouth_threshold = 20      # 张嘴阈值（像素），值越大要求张嘴幅度越大

        # 打印初始化信息
        print("=" * 50)
        print("空气绘画板初始化完成！张嘴切色版 V1.4")
        print("摄像头分辨率: 1280x720")
        print("MediaPipe版本: 0.10.5 | 启用：手部检测+面部网格（张嘴检测）")
        print("中文字体状态: " + ("已加载" if self.text_renderer.font_path else "使用默认字体"))
        print("固定笔刷大小: " + str(self.brush_fixed_size) + "像素")
        print("张嘴切色配置: 阈值" + str(self.mouth_threshold) + "像素，冷却" + str(self.mouth_cooldown) + "秒")
        print("=" * 50)
        print("\n手势说明：")
        print("1. 食指伸直：绘画（固定笔刷）")
        print("2. 握拳：擦除（擦除半径为笔刷2倍）")
        print("3. 手掌张开：停止绘画/擦除")
        print("4. 张嘴：切换颜色（冷却1.5秒，需一定幅度）")
        print("\n键盘控制：")
        print("  C - 清空画布 | S - 保存作品 | R - 重置设置 | Q/ESC - 退出程序")
        print("=" * 50)

    # ==================== 核心：张嘴检测（MediaPipe标准嘴部关键点） ====================
    def detect_open_mouth(self, frame):
        """
        检测张嘴动作，基于MediaPipe FaceMesh嘴部关键点计算上下唇距离
        返回True/False：是否触发切色
        """
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        if not results.multi_face_landmarks:
            return False

        face_landmarks = results.multi_face_landmarks[0]
        # MediaPipe FaceMesh 标准嘴部关键点（上下唇各取一个核心点）
        upper_lip = face_landmarks.landmark[13]  # 上唇上沿中点
        lower_lip = face_landmarks.landmark[14]  # 下唇下沿中点

        # 转换为像素坐标
        def lm2px(lm): return (int(lm.x * w), int(lm.y * h))
        ul_px = lm2px(upper_lip)
        ll_px = lm2px(lower_lip)

        # 计算上下唇垂直像素距离（核心判断依据）
        mouth_distance = abs(ll_px[1] - ul_px[1])
        current_time = time.time()

        # 触发条件：1.嘴部距离≥阈值 2.超过冷却时间
        if mouth_distance >= self.mouth_threshold and (current_time - self.last_open_mouth_time) > self.mouth_cooldown:
            self.last_open_mouth_time = current_time
            return True
        return False

    # ==================== 核心：张嘴触发颜色切换 ====================
    def switch_color_by_mouth(self):
        """张嘴触发颜色循环切换"""
        current_idx = self.colors.index(tuple(self.current_color))
        next_idx = (current_idx + 1) % len(self.colors)
        self.current_color = self.colors[next_idx]
        current_name = self.color_names[next_idx]
        print("检测到张嘴动作！颜色切换到: " + current_name)

    # ==================== 帧处理（张嘴检测+绘画+擦除） ====================
    def process_frame(self, frame):
        """处理每一帧图像（核心逻辑）"""
        if self.canvas is None:
            self.canvas = np.zeros_like(frame)
        result = self.canvas.copy()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 1. 检测张嘴动作，触发颜色切换
        if self.detect_open_mouth(frame):
            self.switch_color_by_mouth()

        # 2. 手部检测与绘画/擦除（保留原逻辑）
        results = self.hands.process(rgb_frame)
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            h, w, _ = frame.shape
            landmarks = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
            # 关键点坐标
            index_tip = landmarks[8]
            ix, iy = int(index_tip[0] * w), int(index_tip[1] * h)
            middle_tip = landmarks[12]
            ring_tip = landmarks[16]
            pinky_tip = landmarks[20]
            wrist = landmarks[0]

            # 手势1：食指单独伸直 → 绘画
            is_index_up = iy < int(wrist[1] * h)
            is_other_down = all([int(lm[1]*h) > int(wrist[1]*h) for lm in [middle_tip, ring_tip, pinky_tip]])
            if is_index_up and is_other_down:
                self.is_drawing = True
                self.is_erasing = False
                self.mode = DrawingMode.DRAW
                current_point = (ix, iy)
                if self.last_point is not None:
                    cv2.line(self.canvas, self.last_point, current_point, self.current_color, self.brush_fixed_size)
                cv2.circle(result, current_point, self.brush_fixed_size//2, self.current_color, -1)
                self.last_point = current_point

            # 手势2：握拳 → 擦除
            elif all([int(lm[1]*h) > int(wrist[1]*h) for lm in [index_tip, middle_tip, ring_tip, pinky_tip]]):
                self.is_drawing = False
                self.is_erasing = True
                self.mode = DrawingMode.ERASE
                self.last_point = None
                erase_radius = self.brush_fixed_size * 2
                cv2.circle(self.canvas, (ix, iy), erase_radius, (0,0,0), -1)
                cv2.circle(result, (ix, iy), erase_radius, (100,100,100), 2)

            # 手势3：手掌张开 → 停止操作
            elif all([int(lm[1]*h) < int(wrist[1]*h) for lm in [index_tip, middle_tip, ring_tip, pinky_tip]]):
                self.is_drawing = self.is_erasing = False
                self.last_point = None

            # 绘制手部边界框和模式提示
            x_coords = [int(lm[0]*w) for lm in landmarks]
            y_coords = [int(lm[1]*h) for lm in landmarks]
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            padding = 20
            cv2.rectangle(result, (x_min-padding, y_min-padding), (x_max+padding, y_max+padding), (0,255,255), 2)
            # 模式文字
            mode_text = "绘画中" if self.mode == DrawingMode.DRAW else "擦除中"
            mode_color = (0,255,0) if self.mode == DrawingMode.DRAW else (0,0,255)
            result = self.text_renderer.put_text(result, "模式: " + mode_text, (x_min-padding, y_min-padding-30), 16, mode_color)
        else:
            # 未检测到手，重置状态
            self.is_drawing = self.is_erasing = False
            self.last_point = None

        # 叠加摄像头画面（半透明）
        result = cv2.addWeighted(result, 0.7, frame, 0.3, 0)
        return result

    # ==================== 中文UI（当前颜色文字固定白色，适配张嘴切色） ====================
    def draw_chinese_ui(self, frame):
        """绘制中文用户界面（适配张嘴切色）"""
        h, w, _ = frame.shape
        # 1. 顶部信息栏
        info_bar_h = 60
        info_bar = np.zeros((info_bar_h, w, 3), np.uint8)
        info_bar[:] = (50,50,50)
        frame[0:info_bar_h, 0:w] = cv2.addWeighted(frame[0:info_bar_h, 0:w], 0.3, info_bar, 0.7, 0)
        # 当前模式
        mode_text = "绘画模式" if self.mode == DrawingMode.DRAW else "擦除模式"
        mode_color = (0,255,0) if self.mode == DrawingMode.DRAW else (0,0,255)
        frame = self.text_renderer.put_text(frame, "当前模式: " + mode_text, (20,20), 24, mode_color)
        # 当前颜色 - 文字固定为白色
        color_idx = self.colors.index(tuple(self.current_color))
        color_name = self.color_names[color_idx]
        frame = self.text_renderer.put_text(frame, "当前颜色: " + color_name, (w//3,20), 24, (255,255,255))
        # 颜色方块
        color_sq_x = w//3 + 150
        cv2.rectangle(frame, (color_sq_x,15), (color_sq_x+35,50), self.current_color, -1)
        cv2.rectangle(frame, (color_sq_x,15), (color_sq_x+35,50), (255,255,255), 2)

        # 2. 右侧颜色选择面板
        panel_w = 140
        panel_x = w - panel_w - 10
        panel_bg = np.zeros((h, panel_w, 3), np.uint8)
        panel_bg[:] = (40,40,40)
        frame[0:h, panel_x:panel_x+panel_w] = cv2.addWeighted(frame[0:h, panel_x:panel_x+panel_w], 0.3, panel_bg, 0.7, 0)
        # 面板标题
        frame = self.text_renderer.put_text(frame, "颜色选择", (panel_x+30,30), 22, (255,255,255))
        cv2.line(frame, (panel_x+10,55), (panel_x+panel_w-10,55), (200,200,200), 1)
        # 颜色选项
        color_r = 18
        color_spacing = 50
        start_y = 80
        for i, color in enumerate(self.colors):
            y_pos = start_y + i * color_spacing
            cx = panel_x + panel_w // 2
            cv2.circle(frame, (cx, y_pos), color_r, color, -1)
            # 选中颜色加黄色外圈
            if tuple(color) == tuple(self.current_color):
                cv2.circle(frame, (cx, y_pos), color_r+5, (255,255,0), 3)
            # 颜色名称
            frame = self.text_renderer.put_text(frame, self.color_names[i], (panel_x+10, y_pos-8), 16, (255,255,255))

        # 3. 底部操作提示栏（更新为张嘴切色说明）
        bottom_bar_h = 60
        bottom_bar = np.zeros((bottom_bar_h, w, 3), np.uint8)
        bottom_bar[:] = (60,60,60)
        frame[h-bottom_bar_h:h, 0:w] = cv2.addWeighted(frame[h-bottom_bar_h:h, 0:w], 0.3, bottom_bar, 0.7, 0)
        # 操作提示
        tips = [
            "手势控制: 食指伸直-绘画 | 握拳-擦除 | 手掌张开-停止",
            "切色方式: 张嘴（冷却1.5秒，需一定幅度）",
            "键盘控制: C-清空 | S-保存 | R-重置 | Q/ESC-退出"
        ]
        for i, tip in enumerate(tips):
            frame = self.text_renderer.put_text(frame, tip, (20, h-45+i*20), 16, (200,200,0))

        # 4. 版本信息
        version_text = "MediaPipe v0.10.5 | OpenCV v" + cv2.__version__ + " | 固定笔刷" + str(self.brush_fixed_size) + "px"
        cv2.putText(frame, version_text, (w-400, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150,150,150), 1)
        return frame

    # ==================== 工具函数 ====================
    def clear_canvas(self):
        """清空画布"""
        if self.canvas is not None:
            self.canvas.fill(0)
            print("画布已清空")

    def save_painting(self):
        """保存绘画作品"""
        if self.canvas is not None and np.any(self.canvas):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = "空气绘画作品_" + timestamp + ".png"
            if cv2.imwrite(filename, self.canvas):
                print("作品已保存: " + filename + "（" + str(self.canvas.shape[1]) + "x" + str(self.canvas.shape[0]) + "）")
            else:
                print("保存失败，请检查文件权限")
        else:
            print("画布为空，无法保存")

    def reset_settings(self):
        """重置设置"""
        self.current_color = BrushColor.RED.value
        self.mode = DrawingMode.DRAW
        self.clear_canvas()
        print("所有设置已重置为默认（红色+绘画模式+清空画布）")

    # ==================== 主运行循环 ====================
    def run(self):
        """主运行循环"""
        print("启动空气绘画板（张嘴切色版），按Q/ESC退出...")
        while self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                print("警告：无法读取摄像头帧")
                break
            frame = cv2.flip(frame, 1)  # 水平翻转，操作更自然
            frame = self.process_frame(frame)
            frame = self.draw_chinese_ui(frame)
            cv2.imshow('空气绘画板 V1.4（张嘴切色+固定笔刷）', frame)
            # 键盘控制
            key = cv2.waitKey(1) & 0xFF
            if key in [ord('q'), 27]:
                break
            elif key == ord('c'):
                self.clear_canvas()
            elif key == ord('s'):
                self.save_painting()
            elif key == ord('r'):
                self.reset_settings()
        self.release()

    def release(self):
        """释放资源"""
        print("\n释放资源中...")
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        print("程序已正常退出，感谢使用！")

# ==================== 程序入口 ====================
def main():
    """主函数"""
    print("启动空气绘画板（张嘴切色版）...")
    # 检查Pillow
    try:
        import PIL
        print("Pillow已安装，中文显示正常")
    except ImportError:
        print("警告：未安装Pillow，中文可能乱码！请执行：pip install pillow")
    # 运行程序
    try:
        paint_board = AirPaintBoard()
        paint_board.run()
    except Exception as e:
        print("\n程序运行出错: " + str(e))
        import traceback
        traceback.print_exc()
    finally:
        print("\n感谢使用空气绘画板！")

if __name__ == "__main__":
    main()
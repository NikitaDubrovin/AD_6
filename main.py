#!/usr/bin/env python3

import os
import sys
import json
import cv2
import torch
from datetime import datetime, timedelta
from collections import defaultdict
from ultralytics import YOLO
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import whisper
import easyocr
import warnings

warnings.filterwarnings("ignore")

# ====================== КОНФИГУРАЦИЯ ======================
VIDEO_PATH = "input.mp4"          # Можно изменить на любое видео
OUTPUT_DIR = "video_processing_output"
FRAME_STEP_SECONDS = 1.0                # Частота анализа кадров

# Пороги уверенности
YOLO_CONF = 0.45
RESNET_CONF = 0.35
OCR_CONF = 0.6

# Модели
WHISPER_MODEL_SIZE = "base"             # base / small
WHISPER_LANGUAGE = "ru"
OCR_LANGS = ['ru', 'en']

# Склейка близких интервалов
MERGE_THRESHOLD_SEC = 2.0

# ====================== МАППИНГИ ======================
YOLO_CLASS_MAPPING = {
    # Алкоголь
    "bottle": "alcohol",
    "wine glass": "alcohol",
    "cup": "alcohol",
    "drinking glass": "alcohol",
    "wine bottle": "alcohol",
    "beer bottle": "alcohol",
    "beer glass": "alcohol",
    
    # Насилие/оружие
    "knife": "violence",
    "scissors": "violence",
    "baseball bat": "violence",
    "tennis racket": "violence",
    "fork": "violence",
    "hammer": "violence",
    
    # Курение
    "lighter": "smoking",
    
    # Азартные игры
    "cell phone": "ludomania",
    "laptop": "ludomania",
    
    # Наркотики
    "pill bottle": "drugs",
}

RESNET_CLASS_MAPPING = {
    "beer bottle": "alcohol",
    "wine bottle": "alcohol",
    "beer glass": "alcohol",
    "cigarette": "smoking",
    "cigar": "smoking",
    "syringe": "drugs",
    "pill bottle": "drugs",
    "revolver": "violence",
    "rifle": "violence",
    "assault rifle": "violence",
}

KEYWORDS = {
    "alcohol": ["алкоголь", "водка", "пиво", "вино", "бухло", "спирт", "наливай", "коньяк", "шампанское", "ликер", "виски", "ром", "джин", "коктейль", "пивко", "винишко", "drink", "beer", "wine", "vodka", "whiskey", "cocktail", "booze", "alcohol", "liquor"],
    
    "drugs": ["наркотик", "героин", "кокаин", "мет", "амфетамин", "марихуана", "трава", "шишки", "экстази", "лсд", "мефедрон", "соль", "спайс", "крэк", "опиум", "морфин", "drugs", "cocaine", "heroin", "meth", "weed", "marijuana", "ecstasy", "lsd"],
    
    "violence": ["убить", "драка", "избить", "насилие", "убийство", "кровь", "оружие", "лезвия", "нож", "пистолет", "повесят", "отрежу", "удар", "резать", "стрелять", "взорвать", "уничтожить", "смерть", "труп", "kill", "fight", "violence", "murder", "death", "attack", "weapon", "gun", "knife", "blood"],
    
    "smoking": ["сигарета", "курить", "дым", "табак", "вейп", "электронка", "жижа", "никотин", "затяжка", "парить", "smoke", "cigarette", "tobacco", "vape", "nicotine"],
    
    "lgbt": ["лгбт", "гей", "лесби", "трансгендер", "бисексуал", "гомосексуал", "радуга", "прайд", "lgbt", "gay", "lesbian", "transgender", "bisexual", "rainbow", "pride"],
    
    "ludomania": ["казино", "ставки", "азарт", "покер", "рулетка", "игровой автомат", "букмекер", "тотализатор", "клубника", "слоты", "блекджек", "ставок", "крэпс", "gambling", "casino", "bet", "slot", "poker", "roulette"],
    
    "extremism": ["экстремизм", "теракт", "джихад", "исламист", "нацист", "скинхед", "фашист", "свастика", "расизм", "ксенофобия", "extremism", "jihad", "terror", "nazi", "racism", "swastika", "fascist"],
    
    "vandalism": ["вандализм", "граффити", "надпись", "разрисовал", "испортил", "сломал", "разбил", "поджог", "vandalism", "graffiti", "destroy", "break", "damage"],
}


def create_dir(directory):
    os.makedirs(directory, exist_ok=True)


def format_time(seconds):
    return str(timedelta(seconds=int(seconds)))


class DestructiveContentAnalyzer:
    """Основной класс анализа видео на деструктивный контент"""

    def __init__(self, video_path, output_dir):
        self.video_path = video_path
        self.output_dir = output_dir
        self.frames_dir = os.path.join(output_dir, "frames")
        self.report_path = os.path.join(output_dir, "report.json")
        self.bounding_frames_dir = os.path.join(output_dir, "bounding_frames")

        create_dir(self.output_dir)
        create_dir(self.frames_dir)
        create_dir(self.bounding_frames_dir)

        print(" Загрузка моделей...")
        self.yolo_model = YOLO("yolov8n.pt")
        self.whisper_model = whisper.load_model(WHISPER_MODEL_SIZE)
        self.resnet_model, self.resnet_transform, self.imagenet_labels = self._init_resnet()
        self.ocr_reader = easyocr.Reader(OCR_LANGS, gpu=False)

        print(" Модели успешно загружены")

    def _init_resnet(self):
        """Инициализация ResNet50 (ПЗ6)"""
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.eval()
        transform = weights.transforms()

        with open("imagenet_classes.txt", "r", encoding="utf-8") as f:
            labels = [line.strip() for line in f.readlines()]

        return model, transform, labels

    def draw_yolo_bounding_boxes(self, frame, detections, timestamp, frame_idx):
        """Рисует bounding boxes для YOLO детекций и сохраняет кадр"""
        frame_copy = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            class_name = det["class_name"]
            confidence = det["confidence"]
            subclass = det["subclass"]
            
            # Рисуем прямоугольник
            cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Подготовка текста для подписи
            label = f"{class_name} ({subclass}): {confidence:.2f}"
            
            # Размер текста
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            
            # Рисуем фон для текста
            cv2.rectangle(frame_copy, (x1, y1 - text_h - 5), (x1 + text_w, y1), (0, 255, 0), -1)
            
            # Рисуем текст
            cv2.putText(frame_copy, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        # Сохраняем кадр с bounding boxes
        output_path = os.path.join(self.bounding_frames_dir, f"bbox_frame_{frame_idx:06d}_time_{int(timestamp)}s.jpg")
        cv2.imwrite(output_path, frame_copy)
        
        return frame_copy

    def extract_video_frames(self):
        """ПЗ1 + ПЗ2: Извлечение кадров из видео с помощью OpenCV"""
        print(f" Извлечение кадров каждые {FRAME_STEP_SECONDS} секунду...")
        cap = cv2.VideoCapture(self.video_path)
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.video_duration = total_frames / fps
        self.fps = fps

        step = max(1, int(fps * FRAME_STEP_SECONDS))
        frame_count = 0
        saved_count = 0
        self.frame_info = {}  # индекс_сохранённого : (реальный_номер_кадра, время_в_сек)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % step == 0:
                filename = f"frame_{saved_count:06d}.jpg"
                cv2.imwrite(os.path.join(self.frames_dir, filename), frame)
                self.frame_info[saved_count] = (frame_count, frame_count / fps)
                saved_count += 1

            frame_count += 1

        cap.release()
        self.total_frames = saved_count
        print(f" Извлечено {saved_count} кадров")

    def process_frames(self):
        """Анализ каждого кадра (YOLO + ResNet + OCR) с сохранением bounding boxes для YOLO"""
        print(" Анализ изображений...")
        detections = []

        for i in range(self.total_frames):
            img_path = os.path.join(self.frames_dir, f"frame_{i:06d}.jpg")
            frame = cv2.imread(img_path)
            if frame is None:
                continue

            original_frame_num, timestamp = self.frame_info[i]
            
            # Список для хранения YOLO детекций на текущем кадре (для отрисовки)
            yolo_detections_this_frame = []

            # YOLOv8
            yolo_results = self.yolo_model(frame, verbose=False)
            for result in yolo_results:
                for box in result.boxes:
                    if float(box.conf[0]) < YOLO_CONF:
                        continue
                    class_name = self.yolo_model.names[int(box.cls[0])]
                    subclass = YOLO_CLASS_MAPPING.get(class_name)
                    
                    # Получаем координаты bounding box
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    
                    # Сохраняем информацию для отрисовки
                    yolo_detections_this_frame.append({
                        "bbox": (x1, y1, x2, y2),
                        "class_name": class_name,
                        "confidence": float(box.conf[0]),
                        "subclass": subclass
                    })
                    
                    if subclass:
                        detections.append({
                            "time_sec": timestamp,
                            "subclass": subclass,
                            "confidence": float(box.conf[0]),
                            "source": "yolo"
                        })
            
            # Рисуем bounding boxes для YOLO детекций на текущем кадре
            if yolo_detections_this_frame:
                self.draw_yolo_bounding_boxes(frame, yolo_detections_this_frame, timestamp, i)

            # ResNet50
            try:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)
                tensor = self.resnet_transform(pil_image).unsqueeze(0)

                with torch.no_grad():
                    output = self.resnet_model(tensor)
                probabilities = torch.nn.functional.softmax(output[0], dim=0)
                top_probs, top_indices = torch.topk(probabilities, 3)

                for prob, idx in zip(top_probs, top_indices):
                    if prob.item() < RESNET_CONF:
                        break
                    label = self.imagenet_labels[idx.item()].lower()
                    subclass = RESNET_CLASS_MAPPING.get(label)
                    if subclass:
                        detections.append({
                            "time_sec": timestamp,
                            "subclass": subclass,
                            "confidence": float(prob.item()),
                            "source": "resnet"
                        })
            except:
                pass

            # EasyOCR
            ocr_data = self.ocr_reader.readtext(frame)
            text_content = " ".join([txt for _, txt, conf in ocr_data if conf > OCR_CONF]).lower()

            for subclass_name, word_list in KEYWORDS.items():
                if any(word in text_content for word in word_list):
                    detections.append({
                        "time_sec": timestamp,
                        "subclass": subclass_name,
                        "confidence": 0.82,
                        "source": "ocr"
                    })

        return detections

    def process_audio(self):
        """ПЗ4: Распознавание аудио через Whisper"""
        print(" Распознавание речи...")
        try:
            result = self.whisper_model.transcribe(self.video_path, language=WHISPER_LANGUAGE, fp16=False)
            segments = result.get("segments", [])

            audio_detections = []
            for segment in segments:
                text = segment["text"].strip().lower()
                for subclass_name, word_list in KEYWORDS.items():
                    if any(word in text for word in word_list):
                        audio_detections.append({
                            "start_sec": segment["start"],
                            "end_sec": segment["end"],
                            "subclass": subclass_name,
                            "confidence": 0.93,
                            "source": "whisper"
                        })
                        break
            return audio_detections
        except Exception as e:
            print(f" Ошибка при обработке аудио: {e}")
            return []

    def merge_intervals(self, detections_list, is_audio=False):
        """ПЗ8: Склейка близких по времени детекций (максимальная уверенность)"""
        if not detections_list:
            return []

        merged = []
        groups = defaultdict(list)

        for det in detections_list:
            if is_audio:
                groups[det["subclass"]].append((det["start_sec"], det["end_sec"], det["confidence"]))
            else:
                groups[det["subclass"]].append((det["time_sec"], det["time_sec"] + FRAME_STEP_SECONDS, det["confidence"]))

        for subclass, intervals in groups.items():
            intervals.sort(key=lambda x: x[0])
            current_start, current_end, current_conf = intervals[0]

            for start, end, conf in intervals[1:]:
                if start <= current_end + MERGE_THRESHOLD_SEC:
                    current_end = max(current_end, end)
                    current_conf = max(current_conf, conf)
                else:
                    merged.append((current_start, current_end, subclass, current_conf))
                    current_start, current_end, current_conf = start, end, conf

            merged.append((current_start, current_end, subclass, current_conf))

        return merged

    def create_final_report(self, video_results, audio_results):
        all_detections = []

        for start, end, sub, conf in video_results:
            all_detections.append({
                "startFrame": int(start * self.fps),
                "endFrame": int(end * self.fps),
                "start_time": format_time(start),
                "end_time": format_time(end),
                "time_interval": f"{format_time(start)} - {format_time(end)}",
                "subclass": sub,
                "confidence": round(conf, 3),
                "type": "video"
            })

        for start, end, sub, conf in audio_results:
            all_detections.append({
                "startFrame": int(start * self.fps),
                "endFrame": int(end * self.fps),
                "start_time": format_time(start),
                "end_time": format_time(end),
                "time_interval": f"{format_time(start)} - {format_time(end)}",
                "subclass": sub,
                "confidence": round(conf, 3),
                "type": "audio"
            })

        report = {
            "report_type": "TIME_BASED_REPORT",
            "source_info": {
                "frameCount": int(self.video_duration * self.fps),
                "fps": self.fps,
                "video_duration_formatted": format_time(self.video_duration),
                "analysis_timestamp": datetime.now().isoformat()
            },
            "detections": sorted(all_detections, key=lambda x: x["startFrame"])
        }

        with open(self.report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        return report

    def start_analysis(self):
        self.extract_video_frames()
        video_dets = self.process_frames()
        audio_dets = self.process_audio()

        print(" Выполняется постобработка...")
        merged_video = self.merge_intervals(video_dets, is_audio=False)
        merged_audio = self.merge_intervals(audio_dets, is_audio=True)

        report = self.create_final_report(merged_video, merged_audio)

        print(f"\n Анализ завершён!")
        print(f"   Отчёт сохранён: {self.report_path}")
        print(f"   Кадры с bounding boxes сохранены в: {self.bounding_frames_dir}")
        print(f"   Видео-детекций: {len(merged_video)}")
        print(f"   Аудио-детекций: {len(merged_audio)}")


if __name__ == "__main__":
    video_file = sys.argv[1] if len(sys.argv) > 1 else VIDEO_PATH
    analyzer = DestructiveContentAnalyzer(video_file, OUTPUT_DIR)
    analyzer.start_analysis()
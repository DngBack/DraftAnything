#!/usr/bin/env python3
"""Render manually inspected handwriting annotations. No OCR, model, or network calls."""
import argparse, csv, hashlib, html, json
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Coordinates refer to original images: [left, top, right, bottom], right/bottom exclusive.
# Each item: semantic field, box, verbatim transcription, optional review note.
DATA = {
'bidv': [
('reference_no',[934,73,1024,99],'66523'),
('transaction_date',[935,94,1105,120],'15/05/2024'),
('account_name',[380,128,614,176],'Hoàng Văn Công'),
('account_no',[382,165,593,193],'1163299851'),
('amount_digits',[377,190,563,223],'10 500 000'),
('amount_words',[875,182,1169,235],'Mười triệu năm trăm nghìn'),
('exchange_currency',[566,253,612,280],'USD'),
('exchange_rate',[774,249,869,279],'25.100/USD','Dấu phân cách sau 25 và nét phân cách trước USD hơi mờ; giữ bản đọc dự kiến.'),
('details',[295,278,574,327],'Rút đôi tiền tiết kiệm','Từ thứ hai giống “đôi”; không tự sửa thành “đổi”. Cần kiểm tra lại.'),
('receiver_name',[409,342,613,387],'Hoàng Văn Công'),
('identity_no',[265,378,408,410],'030992541'),
('issue_date',[582,376,754,407],'21/07/2024'),
('issue_place',[903,371,1026,414],'Bộ công an'),
('address',[237,404,738,439],'Thái Thụy, Thái Bình, Việt Nam'),
('phone',[1019,406,1152,434],'09922678'),
],
'lpbank': [
('transaction_date',[951,124,1137,158],'24/03/2020'),
('reference_no',[979,147,1161,185],'4459355'),
('account_name',[310,216,527,257],'Chu Ngọc Lân'),
('account_no',[301,254,473,289],'50677549'),
('bank_branch',[316,288,468,322],'Nam Sách'),
('province_city',[665,283,796,329],'Hải Dương'),
('bank_charge',[893,273,988,304],'50.000'),
('amount_digits',[866,332,1036,361],'1.200.000'),
('amount_words',[859,382,1154,429],'Một tỷ hai trăm triệu'),
('receiver_name',[299,358,524,399],'Chu Thanh Bình'),
('phone',[658,361,810,393],'096788521'),
('identity_no',[326,400,534,435],'030 996 572'),
('issue_date',[289,435,420,463],'21/03/2022'),
('issue_place',[545,428,677,474],'Hải Dương'),
('address',[305,467,800,518],'An Khanh, Nam Sách, Hải Dương','Không thấy rõ dấu sắc trên “Khanh”; không tự bổ sung theo địa danh.'),
('details',[173,530,548,579],'Rút tiền thanh toán nhà'),
],
 'techcombank': [
('reference_no',[710,73,826,104],'2550888'),
('transaction_date',[1032,83,1173,112],'12/01/2024'),
('account_name',[311,138,549,178],'Trần Thị Thu Ngân'),
('account_no',[312,171,510,194],'10028971305'),
('bank_branch',[332,193,467,217],'Thanh Nhàn'),
('province_city',[619,194,714,221],'Hoà Bình'),
('amount_digits',[347,217,521,243],'937.000.000'),
('amount_words',[322,236,626,278],'Chín trăm ba mươi bảy triệu'),
('details',[251,285,532,316],'Rút tiền thanh toán nợ'),
('receiver_name',[302,338,546,375],'Trần Thị Thu Ngân'),
('identity_no',[437,368,586,391],'142875667'),
('issue_date',[237,391,397,418],'25/02/2023'),
('issue_place',[579,392,679,423],'Hoà Bình'),
('address',[219,413,581,445],'An lợi, Thanh Nhàn, Hoà Bình'),
('phone',[211,440,341,467],'09613375'),
('nationality',[586,440,691,467],'Việt Nam'),
],
'vietcombank': [
('transaction_date',[699,84,848,113],'20/03/2021'),
('account_no',[205,174,392,206],'142 8096671'),
('account_name',[217,210,470,256],'Nguyễn Thị Lan Anh'),
('address',[205,253,594,296],'Vĩnh Tường, Vĩnh Lộc, Quảng Nam'),
('bank_name',[243,303,413,337],'VietCombank'),
('amount_digits',[733,171,920,199],'255.000.000'),
('amount_words',[737,211,980,244],'Hai trăm năm mươi'),
('amount_words',[646,244,763,281],'lăm triệu'),
('receiver_name',[209,369,426,419],'Nguyễn Hữu Lộc'),
('identity_no',[262,409,425,437],'035 992 414'),
('issue_date',[195,444,333,471],'15/09/2023'),
('issue_place',[403,439,541,487],'Quảng Nam'),
('receiver_address',[194,473,555,516],'An Bình, Quảng Năng, Quảng','Từ sau “Quảng” thứ nhất đọc gần nhất là “Năng”; không chuẩn hoá thành địa danh khác.'),
('receiver_address',[180,513,249,538],'Nam'),
('details',[240,536,545,583],'Rút tiền mua sắm nguyên'),
('details',[223,570,329,607],'vật liệu'),
]}
MARKS = {
 'bidv':[('charge_included',[889,283,912,304])],
 'lpbank':[('currency_vnd',[921,190,941,213]),('charge_included',[849,246,873,270])],
 'techcombank':[('currency_vnd',[241,258,270,281]),('charge_excluded',[115,508,130,523])],
 'vietcombank':[]
}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
 out=args.output;out.mkdir(parents=True,exist_ok=True)
 for sub in ('crops','annotated','annotations'): (out/sub).mkdir(exist_ok=True)
 font=ImageFont.load_default(size=14)
 docs=[];rows=[];gallery=[]
 for stem,items in DATA.items():
  path=args.source/(stem+'.jpg');im=Image.open(path).convert('RGB');w,h=im.size
  canvas=im.copy();draw=ImageDraw.Draw(canvas);regions=[]
  for i,item in enumerate(items,1):
   field,box,transcription,*notes=item;rid=f'{stem}_{i:03d}';x0,y0,x1,y1=box
   assert 0<=x0<x1<=w and 0<=y0<y1<=h
   crop=f'crops/{rid}.png';im.crop(box).save(out/crop)
   region={'id':rid,'kind':'handwritten_text','field':field,'bbox_xyxy':box,'polygon':[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],'transcription':transcription,'reading_certainty':'uncertain' if notes else 'clear','needs_review':bool(notes),'note':notes[0] if notes else '', 'crop':crop}
   regions.append(region)
   color='#e38a00' if notes else '#08a54c';draw.rectangle((x0,y0,x1-1,y1-1),outline=color,width=2)
   label=str(i);b=draw.textbbox((x0,y0-17),label,font=font);draw.rectangle(b,fill='white');draw.text((x0,y0-17),label,font=font,fill=color)
   rows.append({'image':path.name,**{k:region[k] for k in ('id','kind','field','transcription','reading_certainty','needs_review','note','crop')},'x_min':x0,'y_min':y0,'x_max':x1,'y_max':y1})
   gallery.append(f'<tr><td>{rid}<br>{html.escape(field)}</td><td><img loading="lazy" src="{crop}"></td><td>{html.escape(transcription)}</td><td>{html.escape(region["note"])}</td></tr>')
  for j,(field,box) in enumerate(MARKS[stem],1):
   rid=f'{stem}_mark_{j:03d}';crop=f'crops/{rid}.png';im.crop(box).save(out/crop)
   x0,y0,x1,y1=box
   regions.append({'id':rid,'kind':'handwritten_mark','field':field,'bbox_xyxy':box,'polygon':[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],'transcription':None,'mark_value':'checked','needs_review':False,'crop':crop})
   draw.rectangle((x0,y0,x1-1,y1-1),outline='#1764db',width=2)
  doc={'image':path.name,'width':w,'height':h,'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'regions':regions}
  docs.append(doc);(out/'annotations'/f'{stem}.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n')
  canvas.save(out/'annotated'/f'{stem}.jpg',quality=95)
 counts=Counter(r['kind'] for d in docs for r in d['regions'])
 metadata={'schema_version':'1.0','method':'Direct visual annotation and transcription by the assistant; no OCR/model/service invoked. Pillow used only for crops and rendering.','coordinate_system':'Original pixels, origin top-left; bbox_xyxy=[left,top,right,bottom], right/bottom exclusive. Axis-aligned line/field boxes, not ink masks.','transcription_policy':'Preserve visible wording, amounts, digit sequences and line breaks (one region per line). Spaces inside dates normalized around slashes. Uncertain readings explicitly flagged; ticks have null transcription. No inferred corrections from amount consistency or expected ID/phone length.','counts':dict(counts),'images':docs}
 (out/'detections.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
 with (out/'transcriptions.csv').open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 (out/'index.html').write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><title>Handwriting detections</title><style>body{font:16px sans-serif;margin:24px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:10px}img{max-width:600px;max-height:110px}td:first-child{width:170px}td:last-child{color:#865100}</style><h1>Vùng chữ viết tay và transcription</h1><p>Đọc trực tiếp từ 4 ảnh nguồn. Các chỗ chưa chắc được ghi chú; dấu tick được lưu riêng trong JSON.</p>'+''.join(f'<p><a href="annotated/{s}.jpg">Ảnh đánh dấu {s}</a> · <a href="annotations/{s}.json">JSON</a></p>' for s in DATA)+'<table><tr><th>ID / trường</th><th>Crop gốc</th><th>Transcription</th><th>Cần kiểm tra</th></tr>'+''.join(gallery)+'</table></html>')
 (out/'README.md').write_text('''# Handwriting detection và transcription

Đọc và gán nhãn trực tiếp bằng khả năng thị giác của assistant. Không chạy OCR, không gọi mô hình hay dịch vụ ngoài. Pillow chỉ dùng crop, vẽ khung và xuất ảnh.

- `detections.json`: toàn bộ vùng chữ và dấu tick, kích thước ảnh và SHA-256 nguồn.
- `annotations/*.json`: kết quả riêng từng ảnh.
- `transcriptions.csv`: bảng vùng chữ, tọa độ và bản đọc UTF-8.
- `crops/*.png`: crop nguyên bản theo khung, chưa tách nền/chữ in.
- `annotated/*.jpg`: ảnh có khung và số thứ tự; xanh lá = chữ đọc rõ, cam = cần kiểm tra, xanh dương = dấu tick.
- `index.html`: mở bằng trình duyệt để đối chiếu crop với transcription.
- `generate.py`: dữ liệu gán nhãn cố định và mã tái xuất; không phải detector tự động cho ảnh mới.

Tọa độ pixel trên ảnh gốc, gốc ở góc trên trái: `[left, top, right, bottom]`, cạnh phải/dưới exclusive. Khung theo dòng hoặc trường đơn; trường nhiều dòng có nhiều vùng chung tên `field`, theo thứ tự dòng. Giữ dấu tiếng Việt và các con số nhìn thấy, không suy diễn sửa dữ liệu theo nghiệp vụ. Các dấu phân cách ngày được chuẩn hóa thành `/`. Các dấu tick có `transcription: null` và `mark_value: checked`.

Đây là nhãn thị giác thủ công, không có confidence xác suất được hiệu chuẩn. `reading_certainty` chỉ là nhận xét của người đọc; `needs_review` và `note` chỉ ra các trường mơ hồ. Có thể còn sai sót chưa phát hiện. Nét chữ, dấu chấm dòng kẻ và chữ in đôi khi giao nhau; crop không phải mask chỉ chứa nét viết tay. Chữ mờ xuyên mặt sau và chữ in sẵn không được gán nhãn. Các trường số ngắn hoặc tiền bằng số không khớp tiền bằng chữ được giữ nguyên.

Tái xuất: `python generate.py --source /path/to/giay-rut-tien --output /path/to/detections`
''')
 print(json.dumps({'output':str(out),'images':len(docs),'counts':dict(counts),'needs_review':sum(r.get('needs_review',False) for d in docs for r in d['regions'])},ensure_ascii=False))
if __name__=='__main__': main()

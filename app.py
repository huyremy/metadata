import cv2
import numpy as np
import pywt
import gradio as gr
import json
import struct
import zlib
from PIL import Image
import io
import base64

def make_even_size(img):
    h, w = img.shape[:2]
    new_h = h - (h % 2)
    new_w = w - (w % 2)
    if new_h != h or new_w != w:
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img

def compress_metadata(metadata):
    """Nén metadata để giảm kích thước"""
    compressed = {}
    for i in range(3):
        channel_key = f'channel_{i}'
        if channel_key in metadata:
            U = metadata[channel_key]['U_secret']
            V = metadata[channel_key]['V_secret']
            S = metadata[channel_key]['S_secret']
            
            h, w = metadata[channel_key]['LL_secret_shape']
            
            # Lưu phần quan trọng
            reduced_u = U[:, :min(16, U.shape[1])]
            reduced_v = V[:min(16, V.shape[0]), :]
            S_reduced = S[:min(16, len(S))]
            
            compressed[channel_key] = {
                'U': reduced_u.astype(np.float16).tobytes(),
                'V': reduced_v.astype(np.float16).tobytes(),
                'S': S_reduced.astype(np.float16).tobytes(),
                'U_shape': reduced_u.shape,
                'V_shape': reduced_v.shape,
                'S_len': len(S),
                'LL_shape': (h, w)
            }
    return compressed

def decompress_metadata(compressed):
    """Giải nén metadata"""
    metadata = {}
    for i in range(3):
        channel_key = f'channel_{i}'
        if channel_key in compressed:
            c = compressed[channel_key]
            
            U_reduced = np.frombuffer(bytes(c['U']), dtype=np.float16).reshape(c['U_shape'])
            V_reduced = np.frombuffer(bytes(c['V']), dtype=np.float16).reshape(c['V_shape'])
            S_reduced = np.frombuffer(bytes(c['S']), dtype=np.float16())
            
            h, w = c['LL_shape']
            s_len = c['S_len']
            
            U = np.zeros((h, min(h, w)))
            V = np.zeros((min(h, w), w))
            S = np.zeros(s_len)
            
            U[:, :U_reduced.shape[1]] = U_reduced
            V[:V_reduced.shape[0], :] = V_reduced
            S[:len(S_reduced)] = S_reduced
            
            metadata[channel_key] = {
                'U_secret': U,
                'V_secret': V,
                'S_secret': S,
                'LL_secret_shape': c['LL_shape']
            }
    return metadata

def metadata_to_bytes(metadata):
    """Chuyển metadata thành bytes"""
    try:
        compressed = compress_metadata(metadata)
        
        def default_handler(obj):
            if isinstance(obj, bytes):
                return list(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        json_str = json.dumps(compressed, default=default_handler)
        compressed_data = zlib.compress(json_str.encode('utf-8'))
        return compressed_data
    except Exception as e:
        print(f"Lỗi nén metadata: {e}")
        return None

def bytes_to_metadata(byte_data):
    """Chuyển bytes thành metadata"""
    try:
        decompressed = zlib.decompress(byte_data)
        json_str = decompressed.decode('utf-8')
        compressed = json.loads(json_str)
        
        for key in compressed:
            if isinstance(compressed[key], dict):
                for k, v in compressed[key].items():
                    if k in ['U', 'V', 'S'] and isinstance(v, list):
                        compressed[key][k] = bytes(v)
        
        return decompress_metadata(compressed)
    except Exception as e:
        print(f"Lỗi giải nén metadata: {e}")
        return None

def hide_metadata_in_image(image, metadata_bytes):
    """Giấu metadata vào ảnh sử dụng LSB"""
    if metadata_bytes is None:
        return image
    
    img = image.copy()
    h, w = img.shape[:2]
    
    max_bytes = (h * w * 3) // 8
    data_len = len(metadata_bytes)
    
    if data_len > max_bytes - 8:
        metadata_bytes = metadata_bytes[:max_bytes - 8]
        data_len = len(metadata_bytes)
    
    # Header: MAGIC NUMBER (4 bytes) + độ dài (4 bytes)
    magic = b'STEG'
    header = magic + struct.pack('>I', data_len)
    data = header + metadata_bytes
    
    flat_img = img.flatten()
    
    for i in range(len(data)):
        byte = data[i]
        for bit in range(8):
            idx = i * 8 + bit
            if idx < len(flat_img):
                flat_img[idx] = (flat_img[idx] & 0xFE) | ((byte >> (7 - bit)) & 1)
    
    return flat_img.reshape(img.shape).astype(np.uint8)

def extract_metadata_from_image(image):
    """Trích xuất metadata từ ảnh"""
    img = image.copy()
    h, w = img.shape[:2]
    flat_img = img.flatten()
    
    try:
        # Đọc magic number
        magic_bytes = bytearray()
        for i in range(4):
            byte = 0
            for bit in range(8):
                idx = i * 8 + bit
                if idx < len(flat_img):
                    byte = (byte << 1) | (flat_img[idx] & 1)
            magic_bytes.append(byte)
        
        if bytes(magic_bytes) != b'STEG':
            return None
        
        # Đọc độ dài
        len_bytes = bytearray()
        for i in range(4, 8):
            byte = 0
            for bit in range(8):
                idx = i * 8 + bit
                if idx < len(flat_img):
                    byte = (byte << 1) | (flat_img[idx] & 1)
            len_bytes.append(byte)
        
        data_len = struct.unpack('>I', len_bytes)[0]
        
        if data_len <= 0 or data_len > 100000:
            return None
        
        # Đọc dữ liệu
        data_bytes = bytearray()
        for i in range(data_len):
            byte = 0
            for bit in range(8):
                idx = 64 + i * 8 + bit
                if idx < len(flat_img):
                    byte = (byte << 1) | (flat_img[idx] & 1)
            data_bytes.append(byte)
        
        return bytes_to_metadata(bytes(data_bytes))
        
    except Exception as e:
        print(f"Lỗi trích xuất metadata: {e}")
        return None

def numpy_to_png_bytes(img):
    """Chuyển numpy array thành PNG bytes"""
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    
    if len(img.shape) == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    pil_img = Image.fromarray(img)
    img_bytes = io.BytesIO()
    pil_img.save(img_bytes, format='PNG')
    return img_bytes.getvalue()

def png_bytes_to_numpy(img_bytes):
    """Chuyển PNG bytes thành numpy array"""
    pil_img = Image.open(io.BytesIO(img_bytes))
    img = np.array(pil_img)
    
    if len(img.shape) == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    return img

def embed_image(cover_img, secret_img, alpha=0.02):
    """Nhúng ảnh bí mật"""
    
    if cover_img is None or secret_img is None:
        return None, None, "❌ Vui lòng upload đủ 2 ảnh!"
    
    try:
        # Chuyển PIL sang numpy
        cover = np.array(cover_img)
        secret = np.array(secret_img)
        
        # Xử lý màu sắc
        if len(cover.shape) == 2:
            cover = cv2.cvtColor(cover, cv2.COLOR_GRAY2BGR)
        elif cover.shape[2] == 4:
            cover = cv2.cvtColor(cover, cv2.COLOR_RGBA2BGR)
        else:
            cover = cv2.cvtColor(cover, cv2.COLOR_RGB2BGR)
            
        if len(secret.shape) == 2:
            secret = cv2.cvtColor(secret, cv2.COLOR_GRAY2BGR)
        elif secret.shape[2] == 4:
            secret = cv2.cvtColor(secret, cv2.COLOR_RGBA2BGR)
        else:
            secret = cv2.cvtColor(secret, cv2.COLOR_RGB2BGR)
        
        # Resize nếu cần
        max_size = 512
        h, w = cover.shape[:2]
        if h > max_size or w > max_size:
            scale = max_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            cover = cv2.resize(cover, (new_w, new_h))
        
        cover = make_even_size(cover)
        secret = cv2.resize(secret, (cover.shape[1] // 2, cover.shape[0] // 2))
        
        stego_channels = []
        metadata = {}

        for i in range(3):
            cover_ch = cover[:, :, i].astype(np.float32)
            secret_ch = secret[:, :, i].astype(np.float32)

            coeffs_cover = pywt.dwt2(cover_ch, 'haar')
            LL_cover, (HL, LH, HH) = coeffs_cover

            U_cover, S_cover, V_cover = np.linalg.svd(LL_cover, full_matrices=False)

            coeffs_secret = pywt.dwt2(secret_ch, 'haar')
            LL_secret, _ = coeffs_secret

            U_secret, S_secret, V_secret = np.linalg.svd(LL_secret, full_matrices=False)

            min_len = min(len(S_cover), len(S_secret))
            S_embed = S_cover.copy()
            S_embed[:min_len] += alpha * S_secret[:min_len]

            LL_embed = U_cover[:, :len(S_embed)] @ np.diag(S_embed) @ V_cover[:len(S_embed), :]

            stego_ch = pywt.idwt2((LL_embed, (HL, LH, HH)), 'haar')
            stego_ch = np.clip(stego_ch, 0, 255).astype(np.uint8)
            stego_channels.append(stego_ch)

            metadata[f'channel_{i}'] = {
                'U_secret': U_secret.astype(np.float32),
                'V_secret': V_secret.astype(np.float32),
                'S_secret': S_secret.astype(np.float32),
                'LL_secret_shape': LL_secret.shape
            }

        stego = cv2.merge(stego_channels)
        
        # Giấu metadata
        metadata_bytes = metadata_to_bytes(metadata)
        if metadata_bytes:
            stego_with_metadata = hide_metadata_in_image(stego, metadata_bytes)
        else:
            stego_with_metadata = stego
        
        # Tính PSNR
        psnr = cv2.PSNR(cover, stego)
        
        # Chuyển sang PNG bytes
        stego_bytes = numpy_to_png_bytes(stego_with_metadata)
        
        # Tạo preview
        preview = cv2.cvtColor(stego_with_metadata, cv2.COLOR_BGR2RGB)
        
        # Tạo link download
        b64 = base64.b64encode(stego_bytes).decode()
        download_link = f'<a href="data:image/png;base64,{b64}" download="huyremy_image.png" style="display: inline-block; padding: 10px 20px; background-color: #4CAF50; color: white; text-decoration: none; border-radius: 5px;">📥 Tải ảnh đã nhúng (PNG)</a>'
        
        return preview, download_link, f"✅ Nhúng thành công! PSNR: {psnr:.2f} dB"
        
    except Exception as e:
        return None, None, f"❌ Lỗi: {str(e)}"

def extract_image(stego_bytes, alpha=0.02):
    """Trích xuất ảnh bí mật từ bytes"""
    
    if stego_bytes is None:
        return None, None, "❌ Vui lòng upload ảnh đã nhúng!"
    
    try:
        # Chuyển bytes sang numpy
        stego = png_bytes_to_numpy(stego_bytes)
        
        # Trích xuất metadata
        metadata = extract_metadata_from_image(stego)
        if metadata is None:
            return None, None, "❌ Không tìm thấy data! Hãy chắc chắn bạn dùng ảnh gốc từ tab Embed"
        
        extracted_channels = []
        
        for i in range(3):
            try:
                stego_ch = stego[:, :, i].astype(np.float32)
                
                meta = metadata.get(f'channel_{i}')
                if meta is None:
                    continue
                
                coeffs_stego = pywt.dwt2(stego_ch, 'haar')
                LL_stego, _ = coeffs_stego
                
                U_stego, S_stego, V_stego = np.linalg.svd(LL_stego, full_matrices=False)
                
                U_secret = meta['U_secret']
                V_secret = meta['V_secret']
                S_secret_orig = meta['S_secret']
                
                # Tái tạo LL_secret
                min_len = min(U_secret.shape[1], V_secret.shape[0], len(S_secret_orig))
                LL_extracted = U_secret[:, :min_len] @ np.diag(S_secret_orig[:min_len]) @ V_secret[:min_len, :]
                
                dummy_high = np.zeros_like(LL_extracted)
                coeffs_ex = (LL_extracted, (dummy_high, dummy_high, dummy_high))
                extracted_ch = pywt.idwt2(coeffs_ex, 'haar')
                
                # Chuẩn hóa
                if extracted_ch.min() != extracted_ch.max():
                    extracted_ch = ((extracted_ch - extracted_ch.min()) / 
                                   (extracted_ch.max() - extracted_ch.min()) * 255)
                
                extracted_ch = np.clip(extracted_ch, 0, 255).astype(np.uint8)
                
                # Resize
                h, w = stego.shape[:2]
                extracted_ch = cv2.resize(extracted_ch, (w//2, h//2))
                
                extracted_channels.append(extracted_ch)
                
            except Exception as e:
                continue
        
        if len(extracted_channels) == 3:
            extracted = cv2.merge(extracted_channels)
            extracted = cv2.normalize(extracted, None, 0, 255, cv2.NORM_MINMAX)
            preview = cv2.cvtColor(extracted, cv2.COLOR_BGR2RGB)
            
            extracted_bytes = numpy_to_png_bytes(extracted)
            b64 = base64.b64encode(extracted_bytes).decode()
            download_link = f'<a href="data:image/png;base64,{b64}" download="extracted_secret.png" style="display: inline-block; padding: 10px 20px; background-color: #4CAF50; color: white; text-decoration: none; border-radius: 5px;">📥 Tải ảnh bí mật (PNG)</a>'
            
            return preview, download_link, "✅ Trích xuất thành công!"
        else:
            return None, None, f"❌ Không thể trích xuất ảnh"
            
    except Exception as e:
        return None, None, f"❌ Lỗi: {str(e)}"
css = """
footer {visibility: hidden;}
"""
# Giao diện Gradio với 3 tabs
with gr.Blocks(title="::Two Become One::", css=css) as demo:
    gr.Markdown("""
    <div style="text-align: center; margin-bottom: 20px;">
        <h1>🔐 Two Become One</h1>
        <p style="font-size: 1.1em;">huynq@isi.com.vn - <a href="https://matilda.vn">Matilda.VN</a></p>
    </div>
    """)
    
    with gr.Tabs():
        with gr.TabItem("📥 NHÚNG ẢNH"):
            with gr.Row():
                with gr.Column():
                    cover_input = gr.Image(label="Ảnh cover", type="pil")
                    secret_input = gr.Image(label="Ảnh bí mật", type="pil")
                    alpha_slider = gr.Slider(
                        minimum=0.01, maximum=0.5, value=0.05, step=0.01,
                        label="Hệ số alpha",
                        info="Càng lớn càng dễ trích xuất"
                    )
                    embed_btn = gr.Button("NHÚNG ẢNH", variant="primary", size="lg")
                
                with gr.Column():
                    stego_preview = gr.Image(label="Preview ảnh sau khi nhúng")
                    download_embed = gr.HTML(label="")
                    embed_status = gr.Textbox(label="Trạng thái", interactive=False)
            
            embed_btn.click(
                embed_image,
                inputs=[cover_input, secret_input, alpha_slider],
                outputs=[stego_preview, download_embed, embed_status]
            )
        
        with gr.TabItem("📤 TRÍCH XUẤT"):
            with gr.Row():
                with gr.Column():
                    stego_file = gr.File(
                        label="Upload ảnh đã nhúng (PNG)",
                        file_types=[".png"]
                    )
                    #stego_file= gr.Image(label='Upload ảnh đã nhúng .png', type='pil')

                    alpha_extract_slider = gr.Slider(
                        minimum=0.01, maximum=0.5, value=0.05, step=0.01,
                        label="Hệ số alpha",
                        info="Giống lúc nhúng"
                    )
                    extract_btn = gr.Button("TRÍCH XUẤT ẢNH", variant="primary", size="lg")
                
                with gr.Column():
                    secret_preview = gr.Image(label="Preview ảnh bí mật")
                    download_extract = gr.HTML(label="")
                    extract_status = gr.Textbox(label="Trạng thái", interactive=False)
            
            def extract_from_file(file, alpha):
                if file is None:
                    return None, None, "❌ Vui lòng upload file!"
                with open(file.name, 'rb') as f:
                    img_bytes = f.read()
                return extract_image(img_bytes, alpha)
            
            extract_btn.click(
                extract_from_file,
                inputs=[stego_file, alpha_extract_slider],
                outputs=[secret_preview, download_extract, extract_status]
            )
        
        with gr.TabItem("📚 HƯỚNG DẪN"):
            gr.Markdown("""
            ### 📖 Hướng dẫn sử dụng
            
            **1. Nhúng ảnh:**
            - Upload ảnh cover và ảnh bí mật
            - Chọn hệ số alpha (0.02-0.05 là tốt nhất)
            - Nhấn "NHÚNG ẢNH"
            - **Tải file PNG về máy** (bắt buộc)
            
            **2. Trích xuất:**
            - Upload file PNG vừa tải về
            - Nhấn "TRÍCH XUẤT ẢNH"
            - Tải ảnh bí mật về
            
            ### ⚠️ Lưu ý quan trọng
            - **LUÔN** tải file PNG về máy, không dùng ảnh preview
            - Chỉ dùng file PNG gốc để trích xuất
            - Hệ số alpha phải giống nhau khi nhúng và trích xuất
            - Ảnh càng nhỏ càng dễ xử lý (tự động resize về 512px)
            
            ### ❓ Tại sao ảnh trích xuất không giống 100%?
            - Kỹ thuật này cần ảnh cover gốc để trích xuất chính xác
            - Chúng ta không lưu ảnh cover để bảo mật
            - Kết quả có thể hơi mờ nhưng vẫn nhận ra được nội dung
            """)

if __name__ == "__main__":
    demo.launch(ssr_mode=False, share=True)
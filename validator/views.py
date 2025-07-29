# validator/views.py

from django.shortcuts import render
from django.http import JsonResponse
from django.views import View
from django.core.files.storage import FileSystemStorage
from django.conf import settings
import os
from .utils import validate_image

# --- ایمپورت‌های جدید برای غیرفعال کردن CSRF ---
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_exempt


# این ویو برای نمایش صفحه HTML شما استفاده می‌شود (بدون تغییر)
def upload_page_view(request):
    """
    Renders the main user interface page from your upload.html.
    """
    return render(request, 'validator/upload.html')


# --- دکوراتور csrf_exempt به این کلاس اضافه شده است ---
@method_decorator(csrf_exempt, name='dispatch')
class ImageValidationAPIView(View):
    """
    This API endpoint receives an image, validates it using the local engine,
    and returns a JSON response compatible with the original UI.
    CSRF protection is disabled for this view.
    """
    def post(self, request, *args, **kwargs):
        # --- گام امنیتی: بررسی کلید API از هدر درخواست ---
        provided_key = request.headers.get('X-API-KEY')
        if not provided_key or provided_key != settings.APP_API_KEY:
            return JsonResponse({
                "validation_result": {
                    "status": "error",
                    "reasons": [{"code": 403, "message_en": "Authentication failed. Invalid API Key.", "message_tr": "Kimlik doğrulama başarısız."}]
                }
            }, status=403)

        image_file = request.FILES.get('image')
        if not image_file:
            return JsonResponse({
                "validation_result": {
                    "status": "error",
                    "reasons": [{"code": 400, "message_en": "No image provided in the request.", "message_tr": "Görsel sağlanmadı."}]
                }
            }, status=400)

        # ذخیره موقت تصویر برای ارسال مسیر آن به توابع اعتبارسنجی
        fs = FileSystemStorage(location=os.path.join(settings.MEDIA_ROOT, 'temp'))
        filename = fs.save(image_file.name, image_file)
        image_path = fs.path(filename)

        try:
            # اجرای تابع اصلی اعتبارسنجی
            analysis_result = validate_image(image_path)
        finally:
            # مهم: حذف فایل موقت پس از اتمام کار
            if os.path.exists(image_path):
                os.remove(image_path)

        # بازگرداندن پاسخ نهایی با فرمت JSON مورد انتظار UI
        return JsonResponse(analysis_result)
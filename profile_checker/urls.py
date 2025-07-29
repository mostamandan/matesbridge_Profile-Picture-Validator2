from django.contrib import admin
from django.urls import path
from django.conf import settings
from django.conf.urls.static import static
from validator.views import upload_page_view, ImageValidationAPIView

urlpatterns = [
    path('admin/', admin.site.urls),

    # آدرس صفحه اصلی که UI را نمایش می‌دهد
    path('', upload_page_view, name='upload_page'),

    # آدرس API که UI با آن ارتباط برقرار می‌کند
    path('api/v1/validate-image/', ImageValidationAPIView.as_view(), name='validate_image_api'),
]

# برای سرویس‌دهی فایل‌های استاتیک و مدیا در حالت توسعه
if settings.DEBUG:
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
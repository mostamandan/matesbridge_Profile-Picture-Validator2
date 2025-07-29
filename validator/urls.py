from django.contrib import admin
from django.urls import path
from django.conf import settings
from django.conf.urls.static import static
# Import the new views from the validator app
from validator.views import upload_page_view, ImageValidationAPIView

urlpatterns = [
    path('admin/', admin.site.urls),

    # The main URL that shows your beautiful UI page
    path('', upload_page_view, name='upload_page'),

    # The API endpoint that the JavaScript in your UI will call
    path('api/v1/validate-image/', ImageValidationAPIView.as_view(), name='validate_image_api'),
]

# This is needed for serving static/media files in development mode
if settings.DEBUG:
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
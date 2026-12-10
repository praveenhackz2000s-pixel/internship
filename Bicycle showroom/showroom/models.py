from django.db import models
from django.urls import reverse
from django.utils.text import slugify


class Bike(models.Model):
    """Represents a bicycle showcased in the showroom gallery and detail pages."""

    name = models.CharField(max_length=120)
    slug = models.SlugField(
        max_length=140,
        unique=True,
        blank=True,
        help_text='URL identifier (automatically generated from the name if left blank).',
    )
    category = models.CharField(
        max_length=60,
        default='Road & Touring',
        help_text='Showroom classification, e.g. Randonneur, Road, Gravel, City.',
    )
    tagline = models.CharField(
        max_length=160,
        blank=True,
        help_text='Short subtitle displayed beneath the model name on its detail page.',
    )
    description = models.TextField(
        help_text='Editorial description of the bicycle, its ride character, and build.',
    )
    price = models.DecimalField(
        max_digits=9,
        decimal_places=2,
        help_text='Retail price in USD (or showroom currency).',
    )
    image = models.ImageField(
        upload_to='bikes/',
        blank=True,
        null=True,
        help_text='Studio photograph of the bicycle. Recommended 4:3 landscape aspect ratio.',
    )

    # Key specifications shown on both the gallery card and the detail page
    frame_type = models.CharField(
        max_length=120,
        help_text='Frame material and construction, e.g. Reynolds 853 Lugged Steel.',
    )
    drivetrain = models.CharField(
        max_length=120,
        help_text='Groupset and gearing, e.g. Shimano 105 2x11-speed.',
    )
    weight = models.CharField(
        max_length=40,
        help_text='Complete bicycle weight, e.g. 9.4 kg.',
    )

    # Full specifications shown on the detail page
    fork = models.CharField(max_length=120, blank=True)
    brakes = models.CharField(max_length=120, blank=True)
    wheelset = models.CharField(max_length=120, blank=True)
    tires = models.CharField(max_length=120, blank=True)
    saddle_and_finishing = models.CharField(
        'Saddle & Finishing Kit',
        max_length=160,
        blank=True,
    )
    sizes_available = models.CharField(
        max_length=80,
        blank=True,
        help_text='Available frame sizes, e.g. 52, 54, 56, 58 cm.',
    )
    finish_colour = models.CharField(
        'Finish',
        max_length=80,
        blank=True,
        help_text='Paint or finish name, e.g. Deep British Racing Green.',
    )

    display_order = models.PositiveIntegerField(
        default=0,
        help_text='Lower numbers appear first in the showroom gallery.',
    )
    is_available = models.BooleanField(
        default=True,
        help_text='Uncheck to hide this bicycle from the public showroom.',
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['display_order', 'name']
        verbose_name = 'Bicycle'
        verbose_name_plural = 'Bicycles'

    def __str__(self) -> str:
        return self.name

    def save(self, *args, **kwargs):
        if not self.slug:
            base_slug = slugify(self.name) or 'bicycle'
            slug = base_slug
            counter = 2
            while Bike.objects.filter(slug=slug).exclude(pk=self.pk).exists():
                slug = f'{base_slug}-{counter}'
                counter += 1
            self.slug = slug
        super().save(*args, **kwargs)

    def get_absolute_url(self) -> str:
        return reverse('showroom:bike_detail', kwargs={'slug': self.slug})

    def full_specifications(self) -> list[tuple[str, str]]:
        """Return ordered specification (label, value) pairs for the detail page."""
        specs = [
            ('Category', self.category),
            ('Frame', self.frame_type),
            ('Fork', self.fork),
            ('Drivetrain', self.drivetrain),
            ('Brakes', self.brakes),
            ('Wheelset', self.wheelset),
            ('Tires', self.tires),
            ('Saddle & Finishing', self.saddle_and_finishing),
            ('Weight', self.weight),
            ('Finish', self.finish_colour),
            ('Sizes Available', self.sizes_available),
        ]
        return [(label, value) for label, value in specs if value]


class ContactInquiry(models.Model):
    """Stores visitor inquiries submitted through the home page contact form."""

    name = models.CharField(max_length=120)
    email = models.EmailField()
    bike = models.ForeignKey(
        Bike,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='inquiries',
        verbose_name='Bicycle of Interest',
    )
    message = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)
    is_reviewed = models.BooleanField(default=False)

    class Meta:
        ordering = ['-created_at']
        verbose_name = 'Contact Inquiry'
        verbose_name_plural = 'Contact Inquiries'

    def __str__(self) -> str:
        return f'{self.name} ({self.email}) — {self.created_at:%Y-%m-%d}'

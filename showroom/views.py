from django.contrib import messages
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse

from .forms import ContactInquiryForm
from .models import Bike

# ---------------------------------------------------------------------------
# PLACEHOLDER SHOWROOM DETAILS
# Replace these values with your actual showroom name, address, and hours.
# ---------------------------------------------------------------------------
SHOWROOM_DETAILS = {
    'name': 'Parameshwaran Cycles',
    'tagline': 'Fine Bicycles & Custom Touring Builds',
    'address_line_1': '142 Anna Nagar, Elite Street',
    'address_line_2': 'Chennai 600102',
    'phone': '9273535465374',
    'email': 'parameshwaran123@gamil.com',
    'hours': [
        ('Tuesday – Friday', '10:00 AM – 6:30 PM'),
        ('Saturday', '9:30 AM – 5:00 PM'),
        ('Sunday & Monday', 'By Appointment / Closed'),
    ],
}


def home(request):
    """Render the single-page showroom and process the contact inquiry form."""
    bikes = Bike.objects.filter(is_available=True)

    if request.method == 'POST':
        form = ContactInquiryForm(request.POST)
        if form.is_valid():
            inquiry = form.save()
            messages.success(
                request,
                f'Thank you, {inquiry.name}. Your inquiry has been received and saved for our showroom team.',
            )
            return redirect(f"{reverse('showroom:home')}#contact")
        messages.error(
            request,
            'Please review the highlighted fields below and try submitting again.',
        )
    else:
        initial = {}
        preselected_slug = request.GET.get('bike')
        if preselected_slug:
            selected_bike = bikes.filter(slug=preselected_slug).first()
            if selected_bike:
                initial['bike'] = selected_bike
        form = ContactInquiryForm(initial=initial)

    context = {
        'bikes': bikes,
        'form': form,
        'showroom': SHOWROOM_DETAILS,
        'scroll_to_contact': request.method == 'POST' and not form.is_valid(),
    }
    return render(request, 'showroom/home.html', context)


def bike_detail(request, slug):
    """Display the full specifications and larger photograph for a single bicycle."""
    bike = get_object_or_404(Bike, slug=slug, is_available=True)
    related_bikes = Bike.objects.filter(is_available=True).exclude(pk=bike.pk)[:3]

    context = {
        'bike': bike,
        'specifications': bike.full_specifications(),
        'related_bikes': related_bikes,
        'showroom': SHOWROOM_DETAILS,
    }
    return render(request, 'showroom/bike_detail.html', context)

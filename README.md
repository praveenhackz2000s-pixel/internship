# Parameshwaran Cycles — Classic Bicycle Showroom (Django MVP)

A minimal, responsive, single-page bicycle showroom built with Python and Django, styled with a classical editorial aesthetic and a restrained 4-colour palette.

## Features

- **Single-Page Showroom (`/`)**: Header with navigation, Hero introduction, Bicycle Gallery Grid (photo, name, frame, drivetrain, weight, price), About section, and Contact section (placeholder address, opening hours, and working inquiry form).
- **Bicycle Detail Pages (`/bikes/<slug>/`)**: Larger studio photograph, full technical specification table, and a direct inquiry link that pre-selects the model.
- **Django Admin (`/admin/`)**: Manage bicycles (`Bike`) and review visitor contact submissions (`ContactInquiry`).
- **Ready Out of the Box**: Includes an initial data migration (`0002_seed_placeholder_bikes`) with 6 clearly marked placeholder bicycles and studio illustrations in `media/bikes/`.

---

## Local Setup Steps

1. **Create and activate a virtual environment** (recommended):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   *(On macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`)*

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Run database migrations** (creates `db.sqlite3` and seeds the 6 placeholder bikes):

   ```bash
   python manage.py migrate
   ```

4. *(Optional)* **Create an admin superuser** to add/edit bikes and view contact inquiries:

   ```bash
   python manage.py createsuperuser
   ```

5. **Start the development server**:

   ```bash
   python manage.py runserver
   ```

6. Open `http://127.0.0.1:8000/` in your browser (and `http://127.0.0.1:8000/admin/` for the admin panel).

---

## Customizing Placeholder Content & Colours

- **Bicycles**: Log into `/admin/` to edit or delete the sample bicycles, upload real photographs, and add your own models.
- **Address, Hours & Showroom Name**: Edit the `SHOWROOM_DETAILS` dictionary at the top of `showroom/views.py`, and update the copy in `showroom/templates/showroom/home.html`.
- **Colour Palette (4 Colours)**: Edit the four base CSS variables at the top of `showroom/static/showroom/css/styles.css` (`--color-ink`, `--color-bg`, `--color-accent`, `--color-surface`). All borders, muted text, and hover states automatically derive from those four variables.

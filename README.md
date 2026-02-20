# Y-H2-etl
Extract, Transform, Load from PERSEE files to database for Why H2 project

## Setup Steps

1. **Install PostgreSQL**  
   Install PostgreSQL locally and make sure the service is running. During installation, set and remember the `postgres` superuser password.
Use the installer:
👉 https://www.postgresql.org/download/windows/

2. **Create environment file**  
   Create a `.env` file in the project root with database credentials:
   ```
   DB_HOST=localhost
   DB_PORT=5432
   DB_NAME=your_database_name
   DB_USER=your_username
   DB_PASS=your_password
   ```

3. **Add source files**  
   Place all input files to be processed in the `data/` folder.

4. **Create and activate virtual environment**  
   ```bash
   python -m venv venv
   source venv/bin/activate  # macOS/Linux
   venv\\Scripts\\activate # Windows
   ```

5. **Install requirements**  
   ```bash
   pip install -r requirements.txt
   ```


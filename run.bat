\
        @echo off
        setlocal
        cd /d "%~dp0"
        title JobGuard AI

        where py >nul 2>nul
        if %errorlevel%==0 (
            set "PYTHON_CMD=py -3"
        ) else (
            where python >nul 2>nul
            if errorlevel 1 (
                echo ERROR: Python was not found.
                echo Install Python 3.10 or 3.11 and select "Add Python to PATH".
                pause
                exit /b 1
            )
            set "PYTHON_CMD=python"
        )

        if not exist ".venv\Scripts\python.exe" (
            echo Creating Python virtual environment...
            %PYTHON_CMD% -m venv .venv
            if errorlevel 1 goto :error
        )

        call ".venv\Scripts\activate.bat"
        if errorlevel 1 goto :error

        echo Installing/checking project packages, including ReportLab for PDF export...
        python -m pip install --upgrade pip
        if errorlevel 1 goto :error
        python -m pip install -r requirements.txt
        if errorlevel 1 goto :error

        echo Checking NLTK resources...
        python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
        if errorlevel 1 goto :error

        echo.
        echo Starting JobGuard AI...
        echo Keep this window open and visit http://localhost:8501
        echo.
        streamlit run app.py
        goto :end

        :error
        echo.
        echo Setup failed. Check the error above and your internet connection.
        pause
        exit /b 1

        :end
        endlocal

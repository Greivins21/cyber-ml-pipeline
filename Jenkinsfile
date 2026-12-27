pipeline {
    agent any

    stages {
        stage('1. Test Pipeline & API') {
            steps {
                sh 'python3 -m unittest discover -s tests -v'
            }
        }

        stage('2. Security & Hygiene Check') {
            steps {
                sh '''python3 -c 'lines=[l.strip() for l in open("requirements.txt") if l.strip() and not l.startswith("#")]; assert all("==" in l for l in lines); print(len(lines), "pinned deps OK")' '''
                sh '! git ls-files "*.csv" "*.parquet" "*.zip" | grep -q .'
            }
        }

        stage('3. Build Container') {
            steps {
                sh 'podman build -t cyber-inteligente:ci . || docker build -t cyber-inteligente:ci .'
            }
        }
    }
}

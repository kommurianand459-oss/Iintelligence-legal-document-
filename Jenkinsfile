// =============================================================================
// Jenkins Declarative Pipeline - Intelligent Legal Document Answering
// =============================================================================
pipeline {
    agent any

    environment {
        PYTHON_VERSION = '3.11'
        DOCKER_IMAGE = 'intelligent-legal-qa'
        DOCKER_TAG = "${env.BUILD_NUMBER}"
    }

    stages {
        stage('Code Checkout') {
            steps {
                echo 'Checking out source code from Git repository...'
                checkout scm
            }
        }

        stage('Lint & Standards') {
            steps {
                echo 'Running Flake8 linting and syntax validation...'
                sh '''
                    python3 -m pip install --upgrade pip
                    pip install flake8
                    flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics --exclude=venv,.venv
                '''
            }
        }

        stage('Automated Tests') {
            steps {
                echo 'Executing PyTest test suite with code coverage...'
                sh '''
                    pip install -r requirements-dev.txt
                    pytest tests/ -v --cov=. --cov-report=xml --cov-report=term
                '''
            }
        }

        stage('Docker Build') {
            steps {
                echo 'Building Docker container image...'
                sh "docker build -t ${DOCKER_IMAGE}:${DOCKER_TAG} -t ${DOCKER_IMAGE}:latest ."
            }
        }

        stage('Deploy') {
            when {
                branch 'main'
            }
            steps {
                echo 'Executing automated deployment to Cloud/Staging...'
                sh '''
                    echo "Application container built: ${DOCKER_IMAGE}:${DOCKER_TAG}"
                    echo "Deploy step triggered successfully for branch: ${BRANCH_NAME}"
                '''
            }
        }
    }

    post {
        always {
            echo 'Archiving test and build artifacts...'
            archiveArtifacts artifacts: 'logs/*.log, coverage.xml', allowEmptyArchive: true
            cleanWs()
        }
        success {
            echo 'Pipeline completed successfully! Build is ready for release.'
        }
        failure {
            echo 'Pipeline failed! Check stage logs for errors.'
        }
    }
}

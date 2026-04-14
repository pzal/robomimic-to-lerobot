FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

# Install common dependencies
RUN apt update && apt upgrade -y && \
    apt install -y zsh tzdata ca-certificates wget gettext curl nano neovim less git build-essential software-properties-common cmake sudo iproute2 ptpd pipx htop glances ffmpeg && \
    add-apt-repository universe && apt update && \
    rm /etc/localtime && ln -s /usr/share/zoneinfo/Europe/Warsaw /etc/localtime && \
    curl -s https://packagecloud.io/install/repositories/github/git-lfs/script.deb.sh | bash && \
    apt install -y git-lfs

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.10.4 /uv /uvx /bin

# Rendering libs
RUN apt update && apt install -y libegl1 libgl1

# User setup
ARG USERNAME=dev
ARG UID
ARG GID
ARG RENDER_GID
RUN userdel -r ubuntu && groupadd -g $GID -o $USERNAME 2>/dev/null && \
    useradd -m -u $UID -g $GID -o -s /bin/zsh -d /home/$USERNAME $USERNAME 2>/dev/null && \
    echo "$USERNAME ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers.d/$USERNAME && \
    chmod 440 /etc/sudoers.d/$USERNAME && \
    groupadd -g $RENDER_GID render 2>/dev/null || true && \
    usermod -aG video,$RENDER_GID $USERNAME
USER ${USERNAME}

# Setup python environment
ENV UV_LINK_MODE=copy
ENV UV_PROJECT_ENVIRONMENT="/home/${USERNAME}/.venv"
ENV PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"

WORKDIR /workspace/robomimic-to-lerobot
RUN sudo apt update && sudo apt install -y python3.12-dev
RUN --mount=type=cache,target=/home/${USERNAME}/.cache/uv,uid=${UID},gid=${GID} \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --no-install-project
COPY --chown=${USERNAME}:${USERNAME} . .
RUN uv sync --frozen

# V2R NPR-port env (vp01): everything under /var/tmp/wangxu-v2r-npr, nothing new in ~
export V2R=/var/tmp/wangxu-v2r-npr
export npm_config_cache=$V2R/cache/npm
export PLAYWRIGHT_BROWSERS_PATH=$V2R/pw-browsers
export XDG_CACHE_HOME=$V2R/cache/xdg
export XDG_CONFIG_HOME=$V2R/cache/xdgcfg
export __GL_SHADER_DISK_CACHE_PATH=$V2R/cache/gl
export PIP_CACHE_DIR=$V2R/cache/pip
export PATH=/home/wangxu/.nvm/versions/node/v22.13.1/bin:$PATH
mkdir -p $npm_config_cache $PLAYWRIGHT_BROWSERS_PATH $XDG_CACHE_HOME $XDG_CONFIG_HOME $__GL_SHADER_DISK_CACHE_PATH $PIP_CACHE_DIR

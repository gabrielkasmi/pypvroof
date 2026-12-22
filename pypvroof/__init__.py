"""
pypvroof - tilt, azimuth and installed capacity of rooftop PV systems from their polygons
"""

__version__ = "0.4.2"

from .dsm import (DSMService, DSMPatch, FetchResult, IGNLidarService, IGNCorrelService, LocalRasterService,
                  WCSService, STACCogService, ArcGISImageService, get_service)
from .catalog import available_services
from .theilsen import TheilSenParams
from .lod2 import LOD2Service
from .bulk import characterize_roofs
from .capacity import installed_capacity

__all__ = [
    'characterize_roofs',
    'installed_capacity',
    'TheilSenParams',
    'DSMService',
    'DSMPatch',
    'FetchResult',
    'IGNLidarService',
    'IGNCorrelService',
    'LocalRasterService',
    'WCSService',
    'STACCogService',
    'ArcGISImageService',
    'LOD2Service',
    'get_service',
    'available_services',
]

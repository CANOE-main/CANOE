# Transportation Sector

For in-depth details about the transportation sector: [Detailed Transportation](https://canoe-main.github.io/canoe-transportation/)

The transportation sector model aggregates data from several key industrial and governmental sources:

*   **NRCan Comprehensive Energy Use Database (CEUD):** Base-year passenger-km and tonne-km, vehicle stock, and off-road energy by province.
*   **StatCan and Ontario MTO registrations:** Fuel shares of the existing stock, vehicle ages and medium-truck weight classes.
*   **NREL Transportation ATB:** Efficiencies and prices of new road vehicles.
*   **NRCan and EPA fuel consumption ratings, EPA OMEGA:** Light-duty efficiencies and the sales shares of each electric range.
*   **ANL GREET:** Vehicle-cycle (embodied) emissions of new road vehicles.
*   **Dunsky, NREL AFDC, RAMP-mobility:** Charger costs, powers and port mixes, public charging ports, and the light-duty charging profile.

## Processing and Assumptions

*   **Vintaging:** Existing vehicles are grouped into the existing periods and retire along survival curves (or fixed lifetimes); vintages below a tolerance are left out.
*   **Electric ranges:** Light-duty battery-electric and plug-in hybrid vehicles are represented per range, with US sales shares as floors, or as one archetype per class.
*   **Chargers:** Chargers and H2 stations are technologies between the sector's electricity or hydrogen and the vehicles; light-duty chargers follow the charging profile.
*   **Costs:** Every cost is converted to Canadian dollars of the model's currency year.
